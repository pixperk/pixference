//! the kernels. each writes into a dst slice the caller owns, none allocate.
//!
//! matrix       the shape is the operation. rank 2 only
//! row          the last dimension is the axis, the rest are independent rows
//! elementwise  the shape is irrelevant, walk data flat
//! quantized    b is q8_0, 32 weights a scale. decode only, M is 1

const std = @import("std");
const tensors = @import("tensors.zig");
const Tensor = tensors.Tensor;
const TensorError = tensors.TensorError;
const V = @Vector(4, f32);
const U = @Vector(4, u32);
const Pool = @import("pool.zig").Pool;
const quant = @import("quant.zig");
const Q = @Vector(4, i8);

// -------------------------------------------------------------------------
// embedding
// -------------------------------------------------------------------------

// wte[id] + wpe[pos], one row per token. pos is the slot, not the id
pub fn embed(wte: Tensor, wpe: Tensor, ids: []const u64, pos: u64, dst: []f32) TensorError!Tensor {
    if (wte.rank != 2 or wpe.rank != 2) return TensorError.NotAMatrix;
    if (wte.shape[1] != wpe.shape[1]) return TensorError.InnerDimensionMismatch;
    if (dst.len != ids.len * wte.shape[1]) return TensorError.ShapeMismatch;
    if (pos + ids.len > wpe.shape[0]) return TensorError.IndexOutOfRange;

    const d = wte.shape[1];

    for (ids, 0..) |id, i| {
        // the token is looked up by id, the position by where it sits
        const tok = try wte.row(id);
        const pe = try wpe.row(pos + i);
        for (0..d) |c| {
            dst[i * d + c] = tok.data[c] + pe.data[c];
        }
    }

    return Tensor.init(dst, &.{ ids.len, d });
}

// -------------------------------------------------------------------------
// matrix
// -------------------------------------------------------------------------

// j-split: columns [thread_id*N/n, (thread_id+1)*N/n) of dst. no guards, the caller checked
fn matmulJSlice(a: Tensor, b: Tensor, dst: []f32, thread_id: usize, n: usize) void {
    const M = a.shape[0];
    const N = b.shape[1];
    const K = a.shape[1];

    // (t+1)N/n is also worker t+1's j0, so the strips tile [0,N) with no gap
    const j0 = thread_id * N / n;
    const j1 = (thread_id + 1) * N / n;

    for (0..M) |i| {
        // ikj accumulates, so zero first, but only this worker's strip of this row
        @memset(dst[i * N + j0 .. i * N + j1], 0);
        for (0..K) |k| {
            // one element of a feeds a whole row of b, so hoist it
            const temp = a.data[i * K + k];
            for (j0..j1) |j| {
                dst[i * N + j] += temp * b.data[k * N + j];
            }
        }
    }
}
// k-split: each worker sums a slice of k into its own slab of partial, main adds them
fn matmulKSlice(a: Tensor, b: Tensor, partial: []f32, thread_id: usize, n: usize) void {
    const M = a.shape[0];
    const N = b.shape[1];
    const K = a.shape[1];

    // k, not j: a column needs every row, so only the sum itself can be divided
    const k0 = thread_id * K / n;
    const k1 = (thread_id + 1) * K / n;
    const mine = partial[thread_id * M * N ..][0 .. M * N];

    @memset(mine, 0);
    for (0..M) |i| {
        for (k0..k1) |k| {
            // one element of a feeds a whole row of b, so hoist it
            const temp = a.data[i * K + k];
            for (0..N) |j| {
                mine[i * N + j] += temp * b.data[k * N + j];
            }
        }
    }
}

// C(M,N) = A(M,K) @ B(K,N). j innermost: contiguous reads, 13x, and llvm vectorises it
pub fn matmul(a: Tensor, b: Tensor, dst: []f32) TensorError!Tensor {
    if (a.rank != 2 or b.rank != 2) return TensorError.NotAMatrix;
    if (!a.isContiguous() or !b.isContiguous()) return TensorError.NotContiguous;
    if (a.shape[1] != b.shape[0]) return TensorError.InnerDimensionMismatch;
    if (dst.len != a.shape[0] * b.shape[1]) return TensorError.ShapeMismatch;

    matmulJSlice(a, b, dst, 0, 1);

    return tensors.Tensor.init(dst, &.{ a.shape[0], b.shape[1] });
}

// Job.func's signature exactly: cast back, then run this worker's columns
fn matmulJJob(ctx: *anyopaque, id: usize, n: usize) void {
    const c: *context = @ptrCast(@alignCast(ctx));
    matmulJSlice(c.a, c.b, c.dst, id, n);
}

// Job.func's signature exactly: cast back, then sum this worker's slice of k
fn matmulKJob(ctx: *anyopaque, id: usize, n: usize) void {
    const c: *context = @ptrCast(@alignCast(ctx));
    matmulKSlice(c.a, c.b, c.dst, id, n);
}

// k-split at decode, j-split at prefill only because its scratch would be 151 mb
pub fn matmulPool(a: Tensor, b: Tensor, dst: []f32, pool: ?*Pool) (TensorError || std.mem.Allocator.Error)!Tensor {
    if (a.rank != 2 or b.rank != 2) return TensorError.NotAMatrix;
    if (!a.isContiguous() or !b.isContiguous()) return TensorError.NotContiguous;
    if (a.shape[1] != b.shape[0]) return TensorError.InnerDimensionMismatch;
    if (dst.len != a.shape[0] * b.shape[1]) return TensorError.ShapeMismatch;

    const N = b.shape[1];

    if (pool) |pl| {
        // scratch is n*M*N floats: 147 kb at M=1, 151 mb at a 1024-token prefill
        if (a.shape[0] == 1 and pl.n > 1) {
            const partial = try pl.scratchFor(pl.n * N);
            // a stack local, safe only because run blocks until every worker reports
            var c = context{ .a = a, .b = b, .dst = partial };
            pl.run(.{ .func = matmulKJob, .ctx = &c });
            // f32 addition is not associative, so this answer depends on pl.n
            @memcpy(dst[0..N], partial[0..N]);
            for (1..pl.n) |w| {
                for (dst[0..N], partial[w * N ..][0..N]) |*d, s| d.* += s;
            }
        } else {
            var c = context{ .a = a, .b = b, .dst = dst };
            pl.run(.{ .func = matmulJJob, .ctx = &c });
        }
    } else {
        matmulJSlice(a, b, dst, 0, 1);
    }

    return tensors.Tensor.init(dst, &.{ a.shape[0], N });
}

// columns [thread_id*N/n, (thread_id+1)*N/n) of the output. no guards, the caller checked
fn matmulTSlice(a: Tensor, b: Tensor, dst: []f32, thread_id: usize, n: usize) void {
    const M = a.shape[0];
    const N = b.shape[0];
    const K = a.shape[1];

    for (0..M) |i| {
        const a_off = i * K;
        // (t+1)N/n is also worker t+1's j0, so the strips tile [0,N) with no gap
        const j0 = thread_id * N / n;
        const j1 = (thread_id + 1) * N / n;
        for (j0..j1) |j| {
            const b_off = j * K;
            var acc: [4]V = @splat(@splat(0));
            var k: usize = 0;

            // both rows walk stride 1, so this is a dot product, no ikj flip
            while (k + 16 <= K) : (k += 16) {
                inline for (0..4) |g| {
                    const av = @as(*align(1) const V, @ptrCast(a.data.ptr + a_off + k + g * 4)).*;
                    const bv = @as(*align(1) const V, @ptrCast(b.data.ptr + b_off + k + g * 4)).*;
                    acc[g] += av * bv;
                }
            }
            var v: V = @splat(0);
            for (acc) |x| v += x;
            var sum = @reduce(.Add, v);
            while (k < K) : (k += 1) sum += a.data[a_off + k] * b.data[b_off + k];
            dst[i * N + j] = sum;
        }
    }
}

// the three things either slice needs, smuggled through one *anyopaque
const context = struct {
    a: Tensor,
    b: Tensor,
    dst: []f32,
};

// Job.func's signature exactly: cast back, then run this worker's columns
fn matmulTJob(ctx: *anyopaque, id: usize, n: usize) void {
    const c: *context = @ptrCast(@alignCast(ctx));
    matmulTSlice(c.a, c.b, c.dst, id, n);
}

// matmulT with the N columns split across the pool. a null pool is the serial path
pub fn matmulTPool(a: Tensor, b: Tensor, dst: []f32, pool: ?*Pool) TensorError!Tensor {
    if (a.rank != 2 or b.rank != 2) return TensorError.NotAMatrix;
    if (!a.isContiguous() or !b.isContiguous()) return TensorError.NotContiguous;
    if (a.shape[1] != b.shape[1]) return TensorError.InnerDimensionMismatch;
    if (dst.len != a.shape[0] * b.shape[0]) return TensorError.ShapeMismatch;

    if (pool) |pl| {
        // a stack local, safe only because run blocks until every worker reports
        var c = context{ .a = a, .b = b, .dst = dst };
        pl.run(.{ .func = matmulTJob, .ctx = &c });
    } else {
        matmulTSlice(a, b, dst, 0, 1);
    }

    return Tensor.init(dst, &.{ a.shape[0], b.shape[0] });
}

// a (M,K) @ b (N,K)^T -> dst (M,N). b stays as stored, so no 154 mb transpose
pub fn matmulT(a: Tensor, b: Tensor, dst: []f32) TensorError!Tensor { // a @ b^T
    if (a.rank != 2 or b.rank != 2) return TensorError.NotAMatrix;
    if (!a.isContiguous() or !b.isContiguous()) return TensorError.NotContiguous;
    // the one guard matmul does differently: k is b's columns, not its rows
    if (a.shape[1] != b.shape[1]) return TensorError.InnerDimensionMismatch;
    if (dst.len != a.shape[0] * b.shape[0]) return TensorError.ShapeMismatch;

    matmulTSlice(a, b, dst, 0, 1);

    return Tensor.init(dst, &.{ a.shape[0], b.shape[0] });
}

// -------------------------------------------------------------------------
// quantized matrix: b is q8_0, so the kernel pays a convert per weight and
// reads 1.0625 bytes instead of 4. two access patterns, two kernels
// -------------------------------------------------------------------------

const qcontext = struct {
    a: Tensor,
    b: quant.Tensor,
    dst: []f32,
};

// Job.func's signature exactly: cast back, then sum this worker's slice of k
fn matmulQ8KJob(ctx: *anyopaque, id: usize, n: usize) void {
    const c: *qcontext = @ptrCast(@alignCast(ctx));
    matmulQ8KSlice(c.a, c.b, c.dst, id, n);
}

// j is the contiguous axis here, so temp * d is hoisted once per 32 columns
fn matmulQ8KSlice(a: Tensor, b: quant.Tensor, partial: []f32, thread_id: usize, n: usize) void {
    const M = a.shape[0];
    const N = b.shape[1];
    const K = a.shape[1];
    const gpr = N / 32;

    const k0 = thread_id * K / n;
    const k1 = (thread_id + 1) * K / n;
    const mine = partial[thread_id * M * N ..][0 .. M * N];

    @memset(mine, 0);
    for (0..M) |i| {
        for (k0..k1) |k| {
            const temp = a.data[i * K + k];
            for (0..gpr) |g| {
                const sd: V = @splat(temp * @as(f32, @floatCast(b.scales[k * gpr + g])));
                inline for (0..8) |c| {
                    const o = g * 32 + c * 4;
                    const qv: Q = b.q[k * N + o ..][0..4].*;
                    const fv: V = @floatFromInt(qv);
                    const acc: V = mine[i * N + o ..][0..4].*;
                    mine[i * N + o ..][0..4].* = @mulAdd(V, sd, fv, acc);
                }
            }
        }
    }
}

// C(M,N) = A(M,K) @ B(K,N), B quantized. decode only: M is 1 and the k-split pays
// legacy: no callers since 19dd92f stored the block weights transposed
pub fn matmulQ8Pool(a: Tensor, b: quant.Tensor, dst: []f32, pool: ?*Pool) (TensorError || std.mem.Allocator.Error)!Tensor {
    if (a.rank != 2) return TensorError.NotAMatrix;
    if (!a.isContiguous()) return TensorError.NotContiguous;
    if (a.shape[1] != b.shape[0]) return TensorError.InnerDimensionMismatch;
    if (dst.len != a.shape[0] * b.shape[1]) return TensorError.ShapeMismatch;

    const N = b.shape[1];

    if (pool) |pl| {
        if (a.shape[0] == 1 and pl.n > 1) {
            const partial = try pl.scratchFor(pl.n * N);
            // a stack local, safe only because run blocks until every worker reports
            var c = qcontext{ .a = a, .b = b, .dst = partial };
            pl.run(.{ .func = matmulQ8KJob, .ctx = &c });
            // f32 addition is not associative, so this answer depends on pl.n
            @memcpy(dst[0..N], partial[0..N]);
            for (1..pl.n) |w| {
                for (dst[0..N], partial[w * N ..][0..N]) |*d, s| d.* += s;
            }
        } else {
            matmulQ8KSlice(a, b, dst, 0, 1);
        }
    } else {
        matmulQ8KSlice(a, b, dst, 0, 1);
    }

    return tensors.Tensor.init(dst, &.{ a.shape[0], N });
}

// Job.func's signature exactly: cast back, then run this worker's rows of b
fn matmulQ8TJob(ctx: *anyopaque, id: usize, n: usize) void {
    const c: *qcontext = @ptrCast(@alignCast(ctx));
    matmulQ8TSlice(c.a, c.b, c.dst, id, n);
}

// k is contiguous in both, so every output is a dot product and the 32
// products are summed before the scale touches them once
fn matmulQ8TSlice(a: Tensor, b: quant.Tensor, dst: []f32, thread_id: usize, n: usize) void {
    const M = a.shape[0];
    const N = b.shape[0];
    const K = a.shape[1];
    const gpr = K / 32;

    for (0..M) |i| {
        const a_off = i * K;
        const j0 = thread_id * N / n;
        const j1 = (thread_id + 1) * N / n;
        for (j0..j1) |j| {
            const b_off = j * K;
            const g_off = j * gpr;
            var total: V = @splat(0);
            for (0..gpr) |g| {
                var acc: [4]V = @splat(@splat(0));
                inline for (0..8) |c| {
                    const o = g * 32 + c * 4;
                    const av = @as(*align(1) const V, @ptrCast(a.data.ptr + a_off + o)).*;
                    const qv: Q = b.q[b_off + o ..][0..4].*;
                    const fv: V = @floatFromInt(qv);
                    acc[c & 3] = @mulAdd(V, av, fv, acc[c & 3]);
                }
                const d: V = @splat(@as(f32, @floatCast(b.scales[g_off + g])));
                var s: V = @splat(0);
                for (acc) |x| s += x;
                total = @mulAdd(V, s, d, total);
            }
            dst[i * N + j] = @reduce(.Add, total);
        }
    }
}

// C(M,N) = A(M,K) @ B(N,K)^T, B quantized. split by j, so no partials
pub fn matmulQ8TPool(a: Tensor, b: quant.Tensor, dst: []f32, pool: ?*Pool) TensorError!Tensor {
    if (a.rank != 2) return TensorError.NotAMatrix;
    if (!a.isContiguous()) return TensorError.NotContiguous;
    if (a.shape[1] != b.shape[1]) return TensorError.InnerDimensionMismatch;
    if (dst.len != a.shape[0] * b.shape[0]) return TensorError.ShapeMismatch;

    if (pool) |pl| {
        // a stack local, safe only because run blocks until every worker reports
        var c = qcontext{ .a = a, .b = b, .dst = dst };
        pl.run(.{ .func = matmulQ8TJob, .ctx = &c });
    } else {
        matmulQ8TSlice(a, b, dst, 0, 1);
    }

    return Tensor.init(dst, &.{ a.shape[0], b.shape[0] });
}

// -------------------------------------------------------------------------
// row ops: layernorm and softmax reduce a row, addBias broadcasts into one
// -------------------------------------------------------------------------

// each row to mean 0 variance 1, then the learned gamma and beta. eps is the caller's
pub fn layernorm(x: Tensor, gamma: Tensor, beta: Tensor, eps: f32, dst: []f32) TensorError!Tensor {
    if (gamma.rank != 1 or beta.rank != 1) return TensorError.NotAVector;
    if (!x.isContiguous()) return TensorError.NotContiguous;

    const row_len = x.shape[x.rank - 1];
    if (row_len == 0) return TensorError.ZeroLengthDimension;
    const n_rows = x.numel() / row_len;

    if (gamma.shape[0] != row_len or beta.shape[0] != row_len) return TensorError.ShapeMismatch;
    if (dst.len != x.numel()) return TensorError.ShapeMismatch;

    const dn: f64 = @floatFromInt(row_len);

    for (0..n_rows) |r| {
        const base = r * row_len;
        const row = x.data[base..][0..row_len];

        // pass one, the mean. f64 so 768 additions do not drift
        var sum: f64 = 0;
        for (row) |v| sum += v;
        const mu: f32 = @floatCast(sum / dn);

        // pass two. E[x^2]-mu^2 would do it in one, and cancels catastrophically
        sum = 0;
        for (row) |v| {
            const dev = v - mu;
            sum += dev * dev;
        }
        // biased: / row_len, not row_len - 1. unbiased gives -0.042610552, pytorch -0.042635925
        const vari = sum / dn;

        // narrow before the write loop: a neon register holds 4 f32 or 2 f64
        const inv: f32 = @floatCast(1 / @sqrt(vari + eps));

        for (0..row_len) |c| {
            dst[base + c] = (row[c] - mu) * inv * gamma.data[c] + beta.data[c];
        }
    }

    return Tensor.init(dst, x.shape[0..x.rank]);
}

// each row becomes a distribution. -inf falls out as 0, which is how the mask works
pub fn softmax(x: Tensor, dst: []f32) TensorError!Tensor {
    if (!x.isContiguous()) return TensorError.NotContiguous;
    if (dst.len != x.numel()) return TensorError.ShapeMismatch;
    const row_len = x.shape[x.rank - 1];
    if (row_len == 0) return TensorError.ZeroLengthDimension;
    const n_rows = x.numel() / row_len;
    for (0..n_rows) |r| {
        const base = r * row_len;
        const row = x.data[base..][0..row_len];
        // per row, not global: one max for all rows underflows the low ones to 0/0
        var c = row[0];
        for (row[1..]) |v| c = @max(c, v);
        // the exponentials live in dst until the second pass divides them
        var sum: f64 = 0;
        for (0..row_len) |j| {
            const exp = @exp(row[j] - c);
            dst[base + j] = exp;
            sum += exp;
        }

        for (0..row_len) |j| {
            const res: f32 = @floatCast(dst[base + j] / sum);
            dst[base + j] = res;
        }
    }
    return Tensor.init(dst, x.shape[0..x.rank]);
}

// acc[r][c] += bias[c]. one number per output column, the same in every row
pub fn addBias(bias: Tensor, acc: []f32) TensorError!void {
    if (bias.rank != 1) return TensorError.NotAVector;
    const row_len = bias.shape[0];
    if (row_len == 0) return TensorError.ZeroLengthDimension;
    if (acc.len % row_len != 0) return TensorError.ShapeMismatch;
    const n_rows = acc.len / row_len;
    for (0..n_rows) |r| {
        const base = r * row_len;
        for (0..row_len) |c| {
            acc[base + c] += bias.data[c];
        }
    }
}

// -------------------------------------------------------------------------
// elementwise
// -------------------------------------------------------------------------

// e^x = 2^(x*log2e) = 2^n * 2^f, n an integer and f in [-1/2, 1/2]
fn expVec(input: V) V {
    // the bit trick has no overflow check: past 80 the exponent field carries into the sign
    const v = std.math.clamp(input, @as(V, @splat(-80)), @as(V, @splat(80)));
    const log2e = @as(V, @splat(0x1.715476p+0));
    // 1.5*2^23, where an f32's ulp is exactly 1, so adding rounds to the nearest integer
    const magic_number = @as(V, @splat(0x1.8p23));

    // one add does the rounding: z carries n in its low mantissa bits
    const z = @mulAdd(V, v, log2e, magic_number);
    const n = z - magic_number;

    // ln2 in two pieces: hi's low 8 mantissa bits are zero, so n*hi is exact
    const ln2_hi = @as(V, @splat(0x1.62e4p-1));
    const ln2_lo = @as(V, @splat(0x1.7f7d1cp-20));

    // b = v - n*ln2, the leftover the polynomial takes. never bigger than ln2/2
    const t = @mulAdd(V, -n, ln2_hi, v);
    const b = @mulAdd(V, -n, ln2_lo, t);

    // e^b - 1 on |b| < ln2/2: taylor's 1, 1/2, 1/6, 1/24, 1/120 with minimax nudges
    const c1 = @as(V, @splat(0x1.ffffecp-1));
    const c2 = @as(V, @splat(0x1.fffdb6p-2));
    const c3 = @as(V, @splat(0x1.555e66p-3));
    const c4 = @as(V, @splat(0x1.573e2ep-5));
    const c5 = @as(V, @splat(0x1.0e4020p-7));

    // p1 and p2 do not depend on each other, so the chain is 3 deep, not 5
    const u = b * b;
    const p1 = @mulAdd(V, c3, b, c2);
    const p2 = @mulAdd(V, c5, b, c4);
    const mid = @mulAdd(V, p2, u, p1);
    const j = @mulAdd(V, mid, u, c1 * b);

    const e = @as(U, @bitCast(z)) << @as(@Vector(4, u5), @splat(23));
    const one_bits = @as(U, @bitCast(@as(V, @splat(1.0))));
    const k = @as(V, @bitCast(one_bits +% e));

    return @mulAdd(V, j, k, k);
}

// the tanh form, gpt-2's gelu_new. the erf form is off by 4.7e-4 and misses 1e-4
pub fn gelu(x: Tensor, dst: []f32) TensorError!Tensor {
    if (!x.isContiguous()) return TensorError.NotContiguous;
    if (dst.len != x.numel()) return TensorError.ShapeMismatch;

    // gpt-2's tanh form as x*sigmoid(2y), not gelu_quick. @exp is a call, expVec is not
    const k: f32 = @sqrt(8.0 / std.math.pi);
    const c: V = @splat(k);
    const coef: V = @splat(0.044715);
    const one: V = @splat(1);

    var i: usize = 0;
    while (i + 4 <= x.data.len) : (i += 4) {
        // align(1) because Tensor.data also describes the mmap, which starts at byte 14291
        const v = @as(*align(1) const V, @ptrCast(x.data.ptr + i)).*;
        const z = c * (v * (one + coef * v * v));
        dst[i..][0..4].* = v / (one + expVec(-z));
    }
    // the tail wastes three lanes rather than keeping a second copy of the maths
    while (i < x.data.len) : (i += 1) {
        const v = x.data[i];
        const z = k * v * (1 + 0.044715 * v * v);
        dst[i] = v / (1 + expVec(@splat(-z))[0]);
    }

    return Tensor.init(dst, x.shape[0..x.rank]);
}

// acc += src. the residual: one buffer carries the stream, each block adds into it
pub fn addInto(src: Tensor, acc: []f32) TensorError!Tensor {
    if (!src.isContiguous()) return TensorError.NotContiguous;
    if (acc.len != src.numel()) return TensorError.ShapeMismatch;
    for (acc, src.data) |*a, v| a.* += v;
    return Tensor.init(acc, src.shape[0..src.rank]);
}

// -------------------------------------------------------------------------
// attention: not a primitive. knows about heads, the qkv thirds and causality
// -------------------------------------------------------------------------

// q.k/sqrt(hd) per (head, asker, askee), masked. one dot product per triple
//
// q is (n_q, d), k is (n_kv, d). two counts, not one T
//
//   prefill n_q=3 n_kv=3          decode n_q=1 n_kv=4
//        k0 k1 k2                      k0 k1 k2 k3
//   q0 [  *  -  - ]               q3 [  *  *  *  * ]
//   q1 [  *  *  - ]
//   q2 [  *  *  * ]               the same bottom row, computed alone
//
// rows 0..2 were finished in earlier steps and cannot change, so decode
// computes one row. n_q < n_kv is what makes it decode, not n_q == 1:
// speculative decoding verifies 8 drafts at once, n_q=8 against n_kv=100
//
// t2 is last because softmax normalises the last dimension: one row per asker
pub fn scores(q: Tensor, k: Tensor, n_heads: u64, dst: []f32) TensorError!Tensor {
    if (q.rank != 2 or k.rank != 2) return TensorError.NotAMatrix;
    if (!q.isContiguous() or !k.isContiguous()) return TensorError.NotContiguous;
    if (n_heads == 0) return TensorError.ZeroLengthDimension;
    const n_q = q.shape[0];
    const n_kv = k.shape[0];
    if (n_q > n_kv) return TensorError.ShapeMismatch;
    if (q.shape[1] != k.shape[1]) return TensorError.ShapeMismatch;
    const d = q.shape[1];
    if (d % n_heads != 0) return TensorError.ShapeMismatch;

    const hd = d / n_heads;
    const hdf: f32 = @floatFromInt(hd);
    const scale: f32 = 1 / @sqrt(hdf);
    if (dst.len != n_heads * n_q * n_kv) return TensorError.ShapeMismatch;

    // query rows are always the last n_q positions, so row t is token offset+t
    const offset = n_kv - n_q; //already + new - new

    for (0..n_heads) |h| { //which head
        for (0..n_q) |t| { //which token is asking
            // t whole rows, then h stripes of hd
            const q_base = t * d + h * hd;
            //generalisation b/w prefill and decode
            const pos = offset + t;
            for (0..n_kv) |t2| { //about which token
                // h whole tables of n_q*n_kv, then t rows of n_kv
                const out = h * n_q * n_kv + t * n_kv + t2;
                // the askee is in the future. -inf, which softmax makes 0
                if (t2 > pos) {
                    dst[out] = -std.math.inf(f32);
                    continue;
                }
                // k has its own tensor now, so the walk is the same as q's
                const k_base = t2 * d + h * hd;
                var acc: [4]V = @splat(@splat(0));
                var i: usize = 0;

                // both rows walk stride 1, so this is a dot product, no ikj flip
                while (i + 16 <= hd) : (i += 16) {
                    inline for (0..4) |g| {
                        const qv = @as(*align(1) const V, @ptrCast(q.data.ptr + q_base + i + g * 4)).*;
                        const kv = @as(*align(1) const V, @ptrCast(k.data.ptr + k_base + i + g * 4)).*;
                        acc[g] += qv * kv;
                    }
                }
                var v: V = @splat(0);
                for (acc) |x| v += x;
                var sum = @reduce(.Add, v);
                while (i < hd) : (i += 1) sum += q.data[q_base + i] * k.data[k_base + i];

                dst[out] = sum * scale;
            }
        }
    }
    return Tensor.init(dst, &.{ n_heads, n_q, n_kv });
}

// sum_t2 probs[h][t][t2] * v[t2], per head. the heads merge by where they write
//
// three layouts in one loop: probs (h, n_q, n_kv), v (n_kv, d), dst (n_q, d)
//
//   w    h*n_q*n_kv + t*n_kv + t2   one scalar, the same read scores wrote
//   v    t2*d + h*hd                v has its own tensor, so no 2*d
//   out  t*d + h*hd                 head h owns columns 64h..64h+63 of row t
//
// dst is (n_q, d) because the residual is d wide and stage 10 adds into it,
// so n_heads*hd must equal d and the h axis vanishes into the write offset
pub fn attnOut(probs: Tensor, v: Tensor, dst: []f32) TensorError!Tensor {
    if (v.rank != 2) return TensorError.NotAMatrix;
    if (!v.isContiguous() or !probs.isContiguous()) return TensorError.NotContiguous;
    if (probs.rank != 3) return TensorError.ShapeMismatch;
    if (probs.shape[2] != v.shape[0]) return TensorError.ShapeMismatch;
    const n_heads = probs.shape[0];
    const n_q = probs.shape[1];
    const n_kv = probs.shape[2];
    if (n_q > n_kv) return TensorError.ShapeMismatch;
    const d = v.shape[1];
    if (d % n_heads != 0) return TensorError.ShapeMismatch;
    const hd = d / n_heads;
    if (dst.len != n_q * d) return TensorError.ShapeMismatch;
    const offset = n_kv - n_q;
    // += below, so every slot needs a zero to start from
    @memset(dst, 0);
    for (0..n_heads) |h| {
        for (0..n_q) |t| {
            // where head h's 64 numbers land inside token t's 768-wide row
            const out_base = t * d + h * hd;
            // pos+1, not n_kv: past the asker's own position the weight is 0
            const pos = offset + t;
            for (0..pos + 1) |t2| {
                const w = probs.data[h * n_q * n_kv + t * n_kv + t2];
                // v has its own tensor now, so the walk matches q's
                const v_base = t2 * d + h * hd;
                // dst[contiguous] += scalar * v[contiguous], so llvm vectorises it
                for (0..hd) |i| {
                    dst[out_base + i] += w * v.data[v_base + i];
                }
            }
        }
    }

    return Tensor.init(dst, &.{ n_q, d });
}

// one (head, asker) pair a row: its scores, its softmax, its weighted sum of v.
// nothing crosses heads, so rows split across workers need no reduction
//
//   rows        n_heads * n_q, indexed h*n_q + t so a worker reuses one k stripe
//   score_buf   the same (n_heads, n_q, n_kv) table scores writes, normalised in place
//   dst         (n_q, d). row (h, t) owns dst[t*d + h*hd ..][0..hd] and nothing else
//
// no mask: the row is pos+1 long, so there is nothing above the diagonal to write
fn attentionSlice(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    n_heads: u64,
    score_buf: []f32,
    dst: []f32,
    thread_id: usize,
    n: usize,
) void {
    const n_q = q.shape[0];
    const n_kv = k.shape[0];
    const d = q.shape[1];
    const hd = d / n_heads;
    const scale: f32 = 1 / @sqrt(@as(f32, @floatFromInt(hd)));
    const offset = n_kv - n_q;

    // (id+1)*rows/n, never id0 + rows/n: the second form drops the remainder
    const rows = n_heads * n_q;
    const r0 = thread_id * rows / n;
    const r1 = (thread_id + 1) * rows / n;

    for (r0..r1) |r| {
        const h = r / n_q;
        const t = r % n_q;
        const pos = offset + t;
        const q_base = t * d + h * hd;
        const row = score_buf[h * n_q * n_kv + t * n_kv ..][0 .. pos + 1];

        // stage 1: q . k over this head's stripe, four chains so none waits
        for (row, 0..) |*s, t2| {
            const k_base = t2 * d + h * hd;
            var acc: [4]V = @splat(@splat(0));
            var i: usize = 0;
            while (i + 16 <= hd) : (i += 16) {
                inline for (0..4) |g| {
                    const qv = @as(*align(1) const V, @ptrCast(q.data.ptr + q_base + i + g * 4)).*;
                    const kv = @as(*align(1) const V, @ptrCast(k.data.ptr + k_base + i + g * 4)).*;
                    acc[g] += qv * kv;
                }
            }
            var vs: V = @splat(0);
            for (acc) |x| vs += x;
            var sum = @reduce(.Add, vs);
            while (i < hd) : (i += 1) sum += q.data[q_base + i] * k.data[k_base + i];
            s.* = sum * scale;
        }

        // stage 2: in place, so probs never needs a buffer of its own. the max
        // contributes exp(0), so den is at least 1 and the divide cannot blow up
        var mx = row[0];
        for (row[1..]) |x| mx = @max(mx, x);
        var den: f32 = 0;
        for (row) |*x| {
            x.* = @exp(x.* - mx);
            den += x.*;
        }
        for (row) |*x| x.* /= den;

        // stage 3: this row owns these hd slots, so no memset of the whole dst
        const out_base = t * d + h * hd;
        @memset(dst[out_base..][0..hd], 0);
        for (row, 0..) |w, t2| {
            const v_base = t2 * d + h * hd;
            for (0..hd) |i| {
                dst[out_base + i] += w * v.data[v_base + i];
            }
        }
    }
}

// the six things a row needs, smuggled through one *anyopaque
const acontext = struct {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    n_heads: u64,
    score_buf: []f32,
    dst: []f32,
};

// Job.func's signature exactly: cast back, then run this worker's rows
fn attentionJob(ctx: *anyopaque, id: usize, n: usize) void {
    const c: *acontext = @ptrCast(@alignCast(ctx));
    attentionSlice(c.q, c.k, c.v, c.n_heads, c.score_buf, c.dst, id, n);
}

// scores, softmax and attnOut in one pass, split by (head, asker). a null pool
// is the serial path. score_buf comes back normalised, not as raw scores
pub fn attentionPool(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    n_heads: u64,
    score_buf: []f32,
    dst: []f32,
    pool: ?*Pool,
) TensorError!Tensor {
    if (q.rank != 2 or k.rank != 2 or v.rank != 2) return TensorError.NotAMatrix;
    if (!q.isContiguous() or !k.isContiguous() or !v.isContiguous()) return TensorError.NotContiguous;
    if (n_heads == 0) return TensorError.ZeroLengthDimension;
    const n_q = q.shape[0];
    const n_kv = k.shape[0];
    if (n_q > n_kv or v.shape[0] != n_kv) return TensorError.ShapeMismatch;
    if (q.shape[1] != k.shape[1] or k.shape[1] != v.shape[1]) return TensorError.ShapeMismatch;
    const d = q.shape[1];
    if (d == 0 or n_q == 0) return TensorError.ZeroLengthDimension;
    if (d % n_heads != 0) return TensorError.ShapeMismatch;
    if (score_buf.len != n_heads * n_q * n_kv) return TensorError.ShapeMismatch;
    if (dst.len != n_q * d) return TensorError.ShapeMismatch;

    if (pool) |pl| {
        // a stack local, safe only because run blocks until every worker reports
        var c = acontext{
            .q = q,
            .k = k,
            .v = v,
            .n_heads = n_heads,
            .score_buf = score_buf,
            .dst = dst,
        };
        pl.run(.{ .func = attentionJob, .ctx = &c });
    } else {
        attentionSlice(q, k, v, n_heads, score_buf, dst, 0, 1);
    }

    return Tensor.init(dst, &.{ n_q, d });
}

// -------------------------------------------------------------------------
// sampling: a row goes in, an index comes out. the index is the token id
// -------------------------------------------------------------------------

// the position of the largest value, not the value. ties go to the lowest
// index, which is what torch.argmax does
pub fn argmax(row: Tensor) TensorError!u64 {
    if (row.rank != 1) return TensorError.NotAVector;
    if (row.shape[0] == 0) return TensorError.ZeroLengthDimension;
    if (!row.isContiguous()) return TensorError.NotContiguous;
    const n = row.numel();
    var arg_best: u64 = 0;
    var best: f32 = row.data[0];
    for (1..n) |j| {
        if (row.data[j] > best) {
            best = row.data[j];
            arg_best = j;
        }
    }

    return arg_best;
}

// -------------------------------------------------------------------------
// tests
// -------------------------------------------------------------------------

// the fixtures below are the old (T, 3d) qkv rows. splitting them here keeps
// every expected number, all of which were checked against torch
fn splitQkv(qkv: []const f32, T: usize, d: usize, q: []f32, k: []f32, v: []f32) void {
    for (0..T) |t| {
        const row = t * 3 * d;
        @memcpy(q[t * d .. t * d + d], qkv[row .. row + d]);
        @memcpy(k[t * d .. t * d + d], qkv[row + d .. row + 2 * d]);
        @memcpy(v[t * d .. t * d + d], qkv[row + 2 * d .. row + 3 * d]);
    }
}

test "scores: agrees with torch, two heads of two" {
    // 1..36 as (3, 12): T=3, d=4, two heads of 2. Nothing is symmetric, so a
    // swapped q/k offset or a wrong head stripe moves every number.
    var buf: [36]f32 = undefined;
    for (&buf, 1..) |*p, i| p.* = @floatFromInt(i);
    var qb: [12]f32 = undefined;
    var kb: [12]f32 = undefined;
    var vb: [12]f32 = undefined;
    splitQkv(&buf, 3, 4, &qb, &kb, &vb);

    const q = try Tensor.init(&qb, &.{ 3, 4 });
    const k = try Tensor.init(&kb, &.{ 3, 4 });

    var dst: [18]f32 = undefined;
    const s = try scores(q, k, 2, &dst);
    try std.testing.expectEqual(@as(u8, 3), s.rank);
    try std.testing.expectEqual([4]u64{ 2, 3, 3, 1 }, s.shape);

    const ninf = -std.math.inf(f32);
    const want = [18]f32{
        12.020816,  ninf,       ninf,
        105.35891,  334.461517, ninf,
        198.697006, 631.44635,  1064.195679,
        37.476662,  ninf,       ninf,
        164.75589,  427.799622, ninf,
        292.035095, 758.725586, 1225.416016,
    };
    for (want, dst) |w, got| {
        if (std.math.isNegativeInf(w)) {
            try std.testing.expect(std.math.isNegativeInf(got));
        } else {
            try std.testing.expectApproxEqRel(w, got, 1e-6);
        }
    }
}

test "scores: the scale is 1/sqrt(hd), exactly" {
    // hd = 4 makes the scale 0.5, exact in f32, so this needs no tolerance
    var qb = [_]f32{ 1, 2, 3, 4, 0, 0, 0, 1 };
    var kb = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 2 };
    const q = try Tensor.init(&qb, &.{ 2, 4 });
    const k = try Tensor.init(&kb, &.{ 2, 4 });

    var dst: [4]f32 = undefined;
    _ = try scores(q, k, 1, &dst);

    try std.testing.expectEqual(@as(f32, 0.5), dst[0]); // 1 * 0.5
    try std.testing.expect(std.math.isNegativeInf(dst[1]));
    try std.testing.expectEqual(@as(f32, 0), dst[2]); // 0 * 0.5
    try std.testing.expectEqual(@as(f32, 1), dst[3]); // 2 * 0.5
}

test "scores: a head only reads its own stripe" {
    // head 0's q and k are nonzero, head 1's are all zero. drop the h*hd
    // offset and head 1 comes out holding head 0's numbers
    var qb = [_]f32{ 1, 1, 0, 0, 1, 1, 0, 0 };
    var kb = [_]f32{ 2, 2, 0, 0, 2, 2, 0, 0 };
    const q = try Tensor.init(&qb, &.{ 2, 4 });
    const k = try Tensor.init(&kb, &.{ 2, 4 });

    var dst: [8]f32 = undefined;
    _ = try scores(q, k, 2, &dst);

    const four_scaled: f32 = 4.0 / @sqrt(@as(f32, 2));
    try std.testing.expectEqual(four_scaled, dst[0]); // head 0
    try std.testing.expectEqual(four_scaled, dst[2]);
    try std.testing.expectEqual(four_scaled, dst[3]);
    try std.testing.expectEqual(@as(f32, 0), dst[4]); // head 1, all zeros
    try std.testing.expectEqual(@as(f32, 0), dst[6]);
    try std.testing.expectEqual(@as(f32, 0), dst[7]);
}

test "scores: the mask is exactly the upper triangle when n_q == n_kv" {
    // six tokens, three heads: 108 entries, 45 of them -inf and 63 finite
    var buf: [6 * 18]f32 = undefined;
    for (&buf, 1..) |*p, i| p.* = @floatFromInt(i % 7);
    var qb: [36]f32 = undefined;
    var kb: [36]f32 = undefined;
    var vb: [36]f32 = undefined;
    splitQkv(&buf, 6, 6, &qb, &kb, &vb);

    const q = try Tensor.init(&qb, &.{ 6, 6 });
    const k = try Tensor.init(&kb, &.{ 6, 6 });

    var dst: [3 * 36]f32 = undefined;
    _ = try scores(q, k, 3, &dst);

    var masked: usize = 0;
    for (0..3) |h| {
        for (0..6) |t| {
            for (0..6) |t2| {
                const val = dst[h * 36 + t * 6 + t2];
                if (t2 > t) {
                    try std.testing.expect(std.math.isNegativeInf(val));
                    masked += 1;
                } else {
                    try std.testing.expect(!std.math.isInf(val) and !std.math.isNan(val));
                }
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 45), masked);
}

test "scores: a decode row equals the bottom row of the prefill it replaces" {
    // the whole premise of a kv cache. q row 2 scored against all three keys
    // has to give exactly what the full (3,3) table has in its last row
    var buf: [36]f32 = undefined;
    for (&buf, 1..) |*p, i| p.* = @floatFromInt(i);
    var qb: [12]f32 = undefined;
    var kb: [12]f32 = undefined;
    var vb: [12]f32 = undefined;
    splitQkv(&buf, 3, 4, &qb, &kb, &vb);

    const k = try Tensor.init(&kb, &.{ 3, 4 });

    var full: [18]f32 = undefined;
    _ = try scores(try Tensor.init(&qb, &.{ 3, 4 }), k, 2, &full);

    // decode: one query, the last one, against the same three keys
    const q_last = try Tensor.init(qb[8..12], &.{ 1, 4 });
    var one: [6]f32 = undefined;
    const s = try scores(q_last, k, 2, &one);
    try std.testing.expectEqual([4]u64{ 2, 1, 3, 1 }, s.shape);

    for (0..2) |h| {
        for (0..3) |t2| {
            try std.testing.expectEqual(full[h * 9 + 2 * 3 + t2], one[h * 3 + t2]);
        }
    }
}

test "scores: a single decode query masks nothing" {
    // n_q=1 against n_kv=4 means pos = 3, so t2 > 3 never fires
    var qb = [_]f32{ 1, 1 };
    var kb = [_]f32{ 1, 0, 0, 1, 1, 1, 2, 2 };
    const q = try Tensor.init(&qb, &.{ 1, 2 });
    const k = try Tensor.init(&kb, &.{ 4, 2 });

    var dst: [4]f32 = undefined;
    _ = try scores(q, k, 1, &dst);
    for (dst) |val| try std.testing.expect(!std.math.isInf(val));
}

test "scores: the offset moves the mask, it does not remove it" {
    // n_q=2 against n_kv=4: rows are tokens 2 and 3, so row 0 masks t2 == 3
    // and row 1 masks nothing. an offset of 0 would mask three of the eight
    var qb = [_]f32{ 1, 1, 1, 1 };
    var kb = [_]f32{ 1, 1, 1, 1, 1, 1, 1, 1 };
    const q = try Tensor.init(&qb, &.{ 2, 2 });
    const k = try Tensor.init(&kb, &.{ 4, 2 });

    var dst: [8]f32 = undefined;
    _ = try scores(q, k, 1, &dst);

    var masked: usize = 0;
    for (dst) |val| {
        if (std.math.isNegativeInf(val)) masked += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), masked);
    try std.testing.expect(std.math.isNegativeInf(dst[3])); // row 0, t2 = 3
}

test "scores: guards" {
    var qb: [12]f32 = undefined;
    var kb: [12]f32 = undefined;
    for (&qb, 1..) |*p, i| p.* = @floatFromInt(i);
    for (&kb, 1..) |*p, i| p.* = @floatFromInt(i);
    var dst: [18]f32 = undefined;

    const q = try Tensor.init(&qb, &.{ 3, 4 });
    const k = try Tensor.init(&kb, &.{ 3, 4 });

    try std.testing.expectError(TensorError.ZeroLengthDimension, scores(q, k, 0, &dst));

    // 4 columns do not split into 5 heads of anything
    try std.testing.expectError(TensorError.ShapeMismatch, scores(q, k, 5, &dst));

    // q and k have to be the same width
    const narrow = try Tensor.init(kb[0..6], &.{ 3, 2 });
    try std.testing.expectError(TensorError.ShapeMismatch, scores(q, narrow, 2, &dst));

    // more askers than tokens is nonsense in both modes
    const k_short = try Tensor.init(kb[0..8], &.{ 2, 4 });
    var small: [12]f32 = undefined;
    try std.testing.expectError(TensorError.ShapeMismatch, scores(q, k_short, 2, &small));

    // dst must hold n_heads * n_q * n_kv
    var tiny: [4]f32 = undefined;
    try std.testing.expectError(TensorError.ShapeMismatch, scores(q, k, 2, &tiny));

    const vec = try Tensor.init(&qb, &.{12});
    try std.testing.expectError(TensorError.NotAMatrix, scores(vec, k, 2, &dst));
    const tr = try q.transpose();
    try std.testing.expectError(TensorError.NotContiguous, scores(tr, k, 2, &dst));
}

test "scores: hd = 64 runs four 16-wide steps and no tail" {
    // every scores test above has hd of 2 or 4, so the vector loop never fires.
    // small integers keep every partial sum exact, so lane order cannot hide
    const d = 128;
    const n_kv = 3;
    var qb: [d]f32 = undefined;
    var kb: [n_kv * d]f32 = undefined;
    for (&qb, 0..) |*p, i| p.* = @as(f32, @floatFromInt(i % 5)) - 2;
    for (&kb, 0..) |*p, j| p.* = @as(f32, @floatFromInt(j % 7)) - 3;

    const q = try Tensor.init(&qb, &.{ 1, d });
    const k = try Tensor.init(&kb, &.{ n_kv, d });

    var dst: [2 * n_kv]f32 = undefined;
    _ = try scores(q, k, 2, &dst);

    // n_q = 1 masks nothing, so the oracle is six plain dot products
    const scale: f32 = 1 / @sqrt(@as(f32, 64));
    for (0..2) |h| {
        for (0..n_kv) |t2| {
            var want: f32 = 0;
            for (0..64) |i| want += qb[h * 64 + i] * kb[t2 * d + h * 64 + i];
            try std.testing.expectEqual(want * scale, dst[h * n_kv + t2]);
        }
    }
}

test "scores: hd = 20 runs one 16-wide step and a tail of four" {
    // 20 is not a multiple of 16, so this is the only test where both halves
    // run. a dropped tail loses the last four products of twenty
    const d = 80;
    const n_kv = 2;
    var qb: [d]f32 = undefined;
    var kb: [n_kv * d]f32 = undefined;
    for (&qb, 0..) |*p, i| p.* = @as(f32, @floatFromInt(i % 5)) - 2;
    for (&kb, 0..) |*p, j| p.* = @as(f32, @floatFromInt(j % 7)) - 3;

    const q = try Tensor.init(&qb, &.{ 1, d });
    const k = try Tensor.init(&kb, &.{ n_kv, d });

    var dst: [4 * n_kv]f32 = undefined;
    _ = try scores(q, k, 4, &dst);

    const scale: f32 = 1 / @sqrt(@as(f32, 20));
    for (0..4) |h| {
        for (0..n_kv) |t2| {
            var want: f32 = 0;
            for (0..20) |i| want += qb[h * 20 + i] * kb[t2 * d + h * 20 + i];
            try std.testing.expectEqual(want * scale, dst[h * n_kv + t2]);
        }
    }
}

test "attnOut: agrees with torch, and row 1 needs two terms" {
    // v rows are [9,10,11,12], [21,22,23,24], [33,34,35,36]. head 0 takes the
    // first two of each, head 1 the last two. row 0 has a single term and
    // would pass even with = for +=, so rows 1 and 2 are the ones that matter
    var buf: [36]f32 = undefined;
    for (&buf, 1..) |*p, i| p.* = @floatFromInt(i);
    var qb: [12]f32 = undefined;
    var kb: [12]f32 = undefined;
    var vb: [12]f32 = undefined;
    splitQkv(&buf, 3, 4, &qb, &kb, &vb);
    const v = try Tensor.init(&vb, &.{ 3, 4 });

    var pbuf = [_]f32{
        1,    0,    0, // head 0
        0.25, 0.75, 0,
        0.5,  0.2,  0.3,
        1,   0,   0, // head 1
        0.6, 0.4, 0,
        0.1, 0.1, 0.8,
    };
    const probs = try Tensor.init(&pbuf, &.{ 2, 3, 3 });

    var dst: [12]f32 = undefined;
    const y = try attnOut(probs, v, &dst);
    try std.testing.expectEqual([4]u64{ 3, 4, 1, 1 }, y.shape);

    // row 1 head 0:  0.25*[9,10] + 0.75*[21,22]  = [18, 19]
    // row 2 head 1:  0.1*[11,12] + 0.1*[23,24] + 0.8*[35,36] = [31.4, 32.4]
    const want = [12]f32{
        9,    10,   11,   12,
        18,   19,   15.8, 16.8,
        18.6, 19.6, 31.4, 32.4,
    };
    for (want, dst) |w, got| try std.testing.expectApproxEqRel(w, got, 1e-6);
}

test "attnOut: a decode row equals the bottom row of the prefill it replaces" {
    // same premise as the scores version, on the other half of attention
    var vb = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const v = try Tensor.init(&vb, &.{ 3, 2 });

    var pfull = [_]f32{ 1, 0, 0, 0.5, 0.5, 0, 0.2, 0.3, 0.5 };
    const probs = try Tensor.init(&pfull, &.{ 1, 3, 3 });
    var full: [6]f32 = undefined;
    _ = try attnOut(probs, v, &full);

    // decode: the last row of those weights, on its own
    const one_row = try Tensor.init(pfull[6..9], &.{ 1, 1, 3 });
    var one: [2]f32 = undefined;
    const y = try attnOut(one_row, v, &one);
    try std.testing.expectEqual([4]u64{ 1, 2, 1, 1 }, y.shape);

    try std.testing.expectEqualSlices(f32, full[4..6], &one);
}

test "attnOut: each head writes its own slice of the row, nothing else" {
    // the merge is the write offset and nothing more
    var vb = [_]f32{ 9, 10, 11, 12, 21, 22, 23, 24 }; // T=2, d=4, two heads of 2
    const v = try Tensor.init(&vb, &.{ 2, 4 });

    var pbuf = [_]f32{
        0, 0, 0, 0, // head 0: no weight anywhere
        1, 0, 0, 1, // head 1: each token on itself
    };
    const probs = try Tensor.init(&pbuf, &.{ 2, 2, 2 });

    var dst: [8]f32 = undefined;
    _ = try attnOut(probs, v, &dst);
    try std.testing.expectEqualSlices(f32, &.{ 0, 0, 11, 12, 0, 0, 23, 24 }, &dst);
}

test "attnOut: dst is zeroed, so calling twice gives the same answer" {
    // it accumulates with +=, so a missing @memset doubles the second call
    var vb = [_]f32{ 9, 10, 11, 12 };
    const v = try Tensor.init(&vb, &.{ 1, 4 });
    var pbuf = [_]f32{1};
    const probs = try Tensor.init(&pbuf, &.{ 1, 1, 1 });

    var dst: [4]f32 = undefined;
    _ = try attnOut(probs, v, &dst);
    _ = try attnOut(probs, v, &dst);
    try std.testing.expectEqualSlices(f32, &.{ 9, 10, 11, 12 }, &dst);
}

test "attnOut: guards" {
    var vb: [12]f32 = undefined;
    for (&vb, 1..) |*p, i| p.* = @floatFromInt(i);
    const v = try Tensor.init(&vb, &.{ 3, 4 });
    var pbuf: [18]f32 = @splat(0);
    const probs = try Tensor.init(&pbuf, &.{ 2, 3, 3 });
    var dst: [12]f32 = undefined;

    const flat = try Tensor.init(&pbuf, &.{ 2, 9 });
    try std.testing.expectError(TensorError.ShapeMismatch, attnOut(flat, v, &dst));

    // probs says n_kv=9 but v has 3 rows
    const oblong = try Tensor.init(&pbuf, &.{ 1, 2, 9 });
    try std.testing.expectError(TensorError.ShapeMismatch, attnOut(oblong, v, &dst));

    // more askers than tokens
    const too_many = try Tensor.init(&pbuf, &.{ 2, 3, 3 });
    var two_rows: [8]f32 = @splat(1);
    const v2 = try Tensor.init(&two_rows, &.{ 2, 4 });
    try std.testing.expectError(TensorError.ShapeMismatch, attnOut(too_many, v2, &dst));

    // dst has to hold n_q * d
    var tiny: [4]f32 = undefined;
    try std.testing.expectError(TensorError.ShapeMismatch, attnOut(probs, v, &tiny));

    const vec = try Tensor.init(&vb, &.{12});
    try std.testing.expectError(TensorError.NotAMatrix, attnOut(probs, vec, &dst));
    const tr = try v.transpose();
    try std.testing.expectError(TensorError.NotContiguous, attnOut(probs, tr, &dst));
}

// a spread that is varied and asymmetric, so a swapped head stripe or a
// transposed walk moves every number rather than cancelling
fn fillSpread(buf: []f32, phase: usize) void {
    for (buf, 0..) |*p, i| {
        const n: usize = ((i + phase) * 37) % 23;
        p.* = @as(f32, @floatFromInt(n)) * 0.05 - 0.5;
    }
}

test "attention: agrees with the three kernels it replaces, n_q = 1" {
    // the three are checked against torch, so they are the oracle here
    const n_heads = 2;
    const hd = 4;
    const d = n_heads * hd;
    const n_q = 1;
    const n_kv = 5;

    var qb: [n_q * d]f32 = undefined;
    var kb: [n_kv * d]f32 = undefined;
    var vb: [n_kv * d]f32 = undefined;
    fillSpread(&qb, 0);
    fillSpread(&kb, 7);
    fillSpread(&vb, 13);

    const q = try Tensor.init(&qb, &.{ n_q, d });
    const k = try Tensor.init(&kb, &.{ n_kv, d });
    const v = try Tensor.init(&vb, &.{ n_kv, d });

    var sa: [n_heads * n_q * n_kv]f32 = undefined;
    var pa: [n_heads * n_q * n_kv]f32 = undefined;
    var want: [n_q * d]f32 = undefined;
    const sc = try scores(q, k, n_heads, &sa);
    const pr = try softmax(sc, &pa);
    _ = try attnOut(pr, v, &want);

    var sb: [n_heads * n_q * n_kv]f32 = undefined;
    var got: [n_q * d]f32 = undefined;
    const out = try attentionPool(q, k, v, n_heads, &sb, &got, null);
    try std.testing.expectEqual(@as(u8, 2), out.rank);
    try std.testing.expectEqual([4]u64{ n_q, d, 1, 1 }, out.shape);

    for (want, got) |w, g| try std.testing.expectApproxEqRel(w, g, 1e-5);
}

test "attention: agrees with the three kernels at n_q = n_kv, so the mask is right" {
    // row t sees t+1 keys. a fused kernel that normalises over all n_kv instead
    // of pos+1 passes the decode test above and fails this one
    const n_heads = 2;
    const hd = 4;
    const d = n_heads * hd;
    const n_q = 3;
    const n_kv = 3;

    var qb: [n_q * d]f32 = undefined;
    var kb: [n_kv * d]f32 = undefined;
    var vb: [n_kv * d]f32 = undefined;
    fillSpread(&qb, 3);
    fillSpread(&kb, 11);
    fillSpread(&vb, 19);

    const q = try Tensor.init(&qb, &.{ n_q, d });
    const k = try Tensor.init(&kb, &.{ n_kv, d });
    const v = try Tensor.init(&vb, &.{ n_kv, d });

    var sa: [n_heads * n_q * n_kv]f32 = undefined;
    var pa: [n_heads * n_q * n_kv]f32 = undefined;
    var want: [n_q * d]f32 = undefined;
    const sc = try scores(q, k, n_heads, &sa);
    const pr = try softmax(sc, &pa);
    _ = try attnOut(pr, v, &want);

    var sb: [n_heads * n_q * n_kv]f32 = undefined;
    var got: [n_q * d]f32 = undefined;
    _ = try attentionPool(q, k, v, n_heads, &sb, &got, null);

    for (want, got) |w, g| try std.testing.expectApproxEqRel(w, g, 1e-5);
}

test "attention: the row split tiles for every worker count" {
    // 12 rows against 1..13 workers, so remainders and n > rows both run. a
    // split that drops the remainder leaves a row at its memset zero
    const n_heads = 6;
    const hd = 4;
    const d = n_heads * hd;
    const n_q = 2;
    const n_kv = 4;
    const rows = n_heads * n_q;

    var qb: [n_q * d]f32 = undefined;
    var kb: [n_kv * d]f32 = undefined;
    var vb: [n_kv * d]f32 = undefined;
    fillSpread(&qb, 1);
    fillSpread(&kb, 5);
    fillSpread(&vb, 17);

    const q = try Tensor.init(&qb, &.{ n_q, d });
    const k = try Tensor.init(&kb, &.{ n_kv, d });
    const v = try Tensor.init(&vb, &.{ n_kv, d });

    var s1: [n_heads * n_q * n_kv]f32 = undefined;
    var want: [n_q * d]f32 = undefined;
    attentionSlice(q, k, v, n_heads, &s1, &want, 0, 1);

    for (1..rows + 2) |n| {
        var sn: [n_heads * n_q * n_kv]f32 = undefined;
        var got: [n_q * d]f32 = @splat(std.math.nan(f32));
        for (0..n) |id| attentionSlice(q, k, v, n_heads, &sn, &got, id, n);
        // bit equal, not approximate: the same row is the same arithmetic
        // whichever worker runs it
        for (want, got) |w, g| try std.testing.expectEqual(w, g);
    }
}

test "attention: hd = 20 runs one 16-wide step and a tail of four" {
    // the only shape where both halves of the dot product run
    const n_heads = 4;
    const hd = 20;
    const d = n_heads * hd;
    const n_q = 1;
    const n_kv = 3;

    var qb: [n_q * d]f32 = undefined;
    var kb: [n_kv * d]f32 = undefined;
    var vb: [n_kv * d]f32 = undefined;
    fillSpread(&qb, 2);
    fillSpread(&kb, 9);
    fillSpread(&vb, 23);

    const q = try Tensor.init(&qb, &.{ n_q, d });
    const k = try Tensor.init(&kb, &.{ n_kv, d });
    const v = try Tensor.init(&vb, &.{ n_kv, d });

    var sa: [n_heads * n_q * n_kv]f32 = undefined;
    var pa: [n_heads * n_q * n_kv]f32 = undefined;
    var want: [n_q * d]f32 = undefined;
    const sc = try scores(q, k, n_heads, &sa);
    const pr = try softmax(sc, &pa);
    _ = try attnOut(pr, v, &want);

    var sb: [n_heads * n_q * n_kv]f32 = undefined;
    var got: [n_q * d]f32 = undefined;
    _ = try attentionPool(q, k, v, n_heads, &sb, &got, null);

    for (want, got) |w, g| try std.testing.expectApproxEqRel(w, g, 1e-5);
}

test "attention: a head writes its own stripe and nothing else" {
    // change head 1's keys and values only. head 0's columns must not move
    const n_heads = 2;
    const hd = 4;
    const d = n_heads * hd;
    const n_kv = 4;

    var qb: [d]f32 = undefined;
    var kb: [n_kv * d]f32 = undefined;
    var vb: [n_kv * d]f32 = undefined;
    fillSpread(&qb, 0);
    fillSpread(&kb, 7);
    fillSpread(&vb, 13);

    var sa: [n_heads * n_kv]f32 = undefined;
    var first: [d]f32 = undefined;
    _ = try attentionPool(
        try Tensor.init(&qb, &.{ 1, d }),
        try Tensor.init(&kb, &.{ n_kv, d }),
        try Tensor.init(&vb, &.{ n_kv, d }),
        n_heads,
        &sa,
        &first,
        null,
    );

    for (0..n_kv) |t2| {
        for (hd..d) |c| {
            kb[t2 * d + c] = -kb[t2 * d + c];
            vb[t2 * d + c] += 1.5;
        }
    }

    var sb: [n_heads * n_kv]f32 = undefined;
    var second: [d]f32 = undefined;
    _ = try attentionPool(
        try Tensor.init(&qb, &.{ 1, d }),
        try Tensor.init(&kb, &.{ n_kv, d }),
        try Tensor.init(&vb, &.{ n_kv, d }),
        n_heads,
        &sb,
        &second,
        null,
    );

    for (0..hd) |c| try std.testing.expectEqual(first[c], second[c]);
    var moved = false;
    for (hd..d) |c| {
        if (first[c] != second[c]) moved = true;
    }
    try std.testing.expect(moved);
}

test "attention: guards" {
    var qb: [8]f32 = undefined;
    var kb: [40]f32 = undefined;
    var vb: [40]f32 = undefined;
    fillSpread(&qb, 0);
    fillSpread(&kb, 1);
    fillSpread(&vb, 2);

    const q = try Tensor.init(&qb, &.{ 1, 8 });
    const k = try Tensor.init(&kb, &.{ 5, 8 });
    const v = try Tensor.init(&vb, &.{ 5, 8 });
    var sbuf: [10]f32 = undefined;
    var dst: [8]f32 = undefined;

    try std.testing.expectError(
        TensorError.ZeroLengthDimension,
        attentionPool(q, k, v, 0, &sbuf, &dst, null),
    );
    // 8 columns do not split into 3 heads
    try std.testing.expectError(
        TensorError.ShapeMismatch,
        attentionPool(q, k, v, 3, &sbuf, &dst, null),
    );
    // more askers than askees is nonsense in both modes
    var tall: [48]f32 = undefined;
    fillSpread(&tall, 3);
    const wide = try Tensor.init(&tall, &.{ 6, 8 });
    var big: [60]f32 = undefined;
    try std.testing.expectError(
        TensorError.ShapeMismatch,
        attentionPool(wide, k, v, 2, &big, &dst, null),
    );
    // score_buf must hold n_heads * n_q * n_kv
    var small: [4]f32 = undefined;
    try std.testing.expectError(
        TensorError.ShapeMismatch,
        attentionPool(q, k, v, 2, &small, &dst, null),
    );
    // dst must hold n_q * d
    var narrow: [4]f32 = undefined;
    try std.testing.expectError(
        TensorError.ShapeMismatch,
        attentionPool(q, k, v, 2, &sbuf, &narrow, null),
    );
    const vec = try Tensor.init(&qb, &.{8});
    try std.testing.expectError(
        TensorError.NotAMatrix,
        attentionPool(vec, k, v, 2, &sbuf, &dst, null),
    );
    const tr = try k.transpose();
    try std.testing.expectError(
        TensorError.NotContiguous,
        attentionPool(q, tr, v, 2, &sbuf, &dst, null),
    );
}

test "embed: one row per token, hand checkable" {
    // Four values per row makes the arithmetic obvious on sight, and the two
    // tables use different magnitudes so a swapped lookup is unmistakable.
    //
    //   wte (4,3)              wpe (2,3)
    //     row0   1   2   3       row0   100   200   300
    //     row1   4   5   6       row1  1000  2000  3000
    //     row2   7   8   9
    //     row3  10  11  12
    var wte_buf = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var wpe_buf = [_]f32{ 100, 200, 300, 1000, 2000, 3000 };
    const wte = try Tensor.init(&wte_buf, &.{ 4, 3 });
    const wpe = try Tensor.init(&wpe_buf, &.{ 2, 3 });

    const ids = [_]u64{ 2, 0 };
    var dst: [6]f32 = undefined;
    const x = try embed(wte, wpe, &ids, 0, &dst);

    // position 0 holds token 2:  wte[2] + wpe[0] =    7+100,   8+200,   9+300
    // position 1 holds token 0:  wte[0] + wpe[1] =   1+1000,  2+2000,  3+3000
    try std.testing.expectEqualSlices(f32, &.{ 107, 208, 309, 1001, 2002, 3003 }, &dst);
    try std.testing.expectEqual([4]u64{ 2, 3, 1, 1 }, x.shape);
    try std.testing.expectEqual(@as(f32, 2002), x.at(.{ 1, 1 }));
}

test "embed: the position index is the position, not the token" {
    // The same token at two positions must come out differently, and two
    // different tokens at the same position must differ by the token only.
    // Swapping `id` and `i` in the two row() calls passes the test above.
    var wte_buf = [_]f32{ 1, 2, 3, 4 }; // (4,1)
    var wpe_buf = [_]f32{ 10, 20, 30, 40 }; // (4,1)
    const wte = try Tensor.init(&wte_buf, &.{ 4, 1 });
    const wpe = try Tensor.init(&wpe_buf, &.{ 4, 1 });

    const same_twice = [_]u64{ 1, 1 }; // token 1 at positions 0 and 1
    var dst: [2]f32 = undefined;
    _ = try embed(wte, wpe, &same_twice, 0, &dst);
    // wte[1]=2, so 2+10 and 2+20
    try std.testing.expectEqualSlices(f32, &.{ 12, 22 }, &dst);
}

test "embed: pos shifts which rows of wpe are read" {
    // the same token at two positions must come out different. without
    // wpe.row(pos + i) every decoded token thinks it is the first word
    var wte_buf = [_]f32{ 100, 200, 300, 400 }; // two tokens, d = 2
    var wpe_buf = [_]f32{ 1, 1, 2, 2, 3, 3 }; // three positions
    const wte = try Tensor.init(&wte_buf, &.{ 2, 2 });
    const wpe = try Tensor.init(&wpe_buf, &.{ 3, 2 });

    const ids = [_]u64{1}; // token 1 is [300, 400]
    var at0: [2]f32 = undefined;
    var at2: [2]f32 = undefined;
    _ = try embed(wte, wpe, &ids, 0, &at0);
    _ = try embed(wte, wpe, &ids, 2, &at2);

    try std.testing.expectEqualSlices(f32, &.{ 301, 401 }, &at0); // + wpe[0]
    try std.testing.expectEqualSlices(f32, &.{ 303, 403 }, &at2); // + wpe[2]
}

test "embed: a decode call reads the same wpe row as the prefill it follows" {
    // prefill three tokens, then embed the third alone at pos 2. the row has
    // to match, or the cache and the recompute disagree about position
    var wte_buf: [12]f32 = undefined;
    for (&wte_buf, 1..) |*q, i| q.* = @floatFromInt(i * 10);
    var wpe_buf: [8]f32 = undefined;
    for (&wpe_buf, 1..) |*q, i| q.* = @floatFromInt(i);
    const wte = try Tensor.init(&wte_buf, &.{ 3, 4 });
    const wpe = try Tensor.init(&wpe_buf, &.{ 2, 4 });

    const all = [_]u64{ 0, 2 };
    var full: [8]f32 = undefined;
    _ = try embed(wte, wpe, &all, 0, &full);

    const last = [_]u64{2};
    var one: [4]f32 = undefined;
    _ = try embed(wte, wpe, &last, 1, &one);

    try std.testing.expectEqualSlices(f32, full[4..8], &one);
}

test "embed: guards, including the two row() gives for free" {
    var wte_buf = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var wpe_buf = [_]f32{ 100, 200, 300, 1000, 2000, 3000 };
    const wte = try Tensor.init(&wte_buf, &.{ 4, 3 });
    const wpe = try Tensor.init(&wpe_buf, &.{ 2, 3 });
    var dst: [6]f32 = undefined;
    const ids = [_]u64{ 2, 0 };

    var too_small: [3]f32 = undefined;
    try std.testing.expectError(TensorError.ShapeMismatch, embed(wte, wpe, &ids, 0, &too_small));

    const v = try Tensor.init(&wte_buf, &.{12});
    try std.testing.expectError(TensorError.NotAMatrix, embed(v, wpe, &ids, 0, &dst));

    // a token id past the end of the vocabulary. row() rejects it, so embed
    // never has to check the vocabulary size itself.
    const bad_id = [_]u64{ 99, 0 };
    try std.testing.expectError(TensorError.IndexOutOfRange, embed(wte, wpe, &bad_id, 0, &dst));

    // more positions than wpe has rows. on the real model wpe has 1024 rows,
    // so this same guard is what enforces GPT-2's context limit.
    const too_long = [_]u64{ 0, 1, 2 };
    var nine: [9]f32 = undefined;
    try std.testing.expectError(TensorError.IndexOutOfRange, embed(wte, wpe, &too_long, 0, &nine));
}

test "matmul: the case you can check on paper" {
    //  [ 1 2 3 ]   [  7  8 ]     [  58  64 ]
    //  [ 4 5 6 ] @ [  9 10 ]  =  [ 139 154 ]
    //              [ 11 12 ]
    // 1*7 + 2*9 + 3*11 = 58
    var abuf = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var bbuf = [_]f32{ 7, 8, 9, 10, 11, 12 };
    var cbuf: [4]f32 = undefined;

    const a = try Tensor.init(&abuf, &.{ 2, 3 });
    const b = try Tensor.init(&bbuf, &.{ 3, 2 });
    const c = try matmul(a, b, &cbuf);

    try std.testing.expectEqualSlices(f32, &.{ 58, 64, 139, 154 }, &cbuf);
    try std.testing.expectEqual([4]u64{ 2, 2, 1, 1 }, c.shape);
    try std.testing.expectEqual([4]u64{ 2, 1, 0, 0 }, c.strides);
    try std.testing.expectEqual(@as(f32, 139), c.at(.{ 1, 0 }));
}

test "matmul: dst is zeroed, so calling twice gives the same answer" {
    // the fast loop order accumulates into dst rather than assigning, so a
    // missing @memset would make the second call add to the first.
    var abuf = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var bbuf = [_]f32{ 7, 8, 9, 10, 11, 12 };
    var cbuf: [4]f32 = undefined;
    const a = try Tensor.init(&abuf, &.{ 2, 3 });
    const b = try Tensor.init(&bbuf, &.{ 3, 2 });

    _ = try matmul(a, b, &cbuf);
    _ = try matmul(a, b, &cbuf);
    try std.testing.expectEqualSlices(f32, &.{ 58, 64, 139, 154 }, &cbuf);
}

test "matmul: an identity matrix leaves the operand alone" {
    var abuf = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var eye = [_]f32{ 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    var cbuf: [6]f32 = undefined;

    const a = try Tensor.init(&abuf, &.{ 2, 3 });
    const ident = try Tensor.init(&eye, &.{ 3, 3 });
    _ = try matmul(a, ident, &cbuf);
    try std.testing.expectEqualSlices(f32, &abuf, &cbuf);
}

test "matmul: rejects bad operands" {
    // The guards run in order: rank, contiguity, inner dimensions, dst length.
    // A test can only reach guard N by satisfying 1 through N-1.
    var abuf = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var bbuf = [_]f32{ 7, 8, 9, 10, 11, 12 };
    var cbuf: [4]f32 = undefined;
    const a = try Tensor.init(&abuf, &.{ 2, 3 });
    const b = try Tensor.init(&bbuf, &.{ 3, 2 });

    const v = try Tensor.init(&abuf, &.{6});
    try std.testing.expectError(TensorError.NotAMatrix, matmul(v, a, &cbuf));

    // inner dims 3 vs 2
    try std.testing.expectError(TensorError.InnerDimensionMismatch, matmul(a, a, &cbuf));

    // a transposed operand is a view with non-natural strides, and contiguity
    // is checked before the shapes, so this fails on the strides alone.
    const tr = try a.transpose();
    var sq = [_]f32{ 1, 0, 0, 1 };
    const eye2 = try Tensor.init(&sq, &.{ 2, 2 });
    var six: [6]f32 = undefined;
    try std.testing.expectError(TensorError.NotContiguous, matmul(tr, eye2, &six));

    var small: [2]f32 = undefined;
    try std.testing.expectError(TensorError.ShapeMismatch, matmul(a, b, &small));
}

test "matmul: a transposed operand works once materialised" {
    // this is the whole workflow for a weight stored the wrong way round:
    // transpose is free, then one copy puts it where a fast loop can read it.
    const gpa = std.testing.allocator;
    var abuf = [_]f32{ 1, 2, 3, 4, 5, 6 }; // (2,3)
    var bbuf = [_]f32{ 7, 8, 9, 10, 11, 12 }; // (2,3), want its transpose

    const a = try Tensor.init(&abuf, &.{ 2, 3 });
    const bt = try (try Tensor.init(&bbuf, &.{ 2, 3 })).transpose(); // (3,2) view
    try std.testing.expect(!bt.isContiguous());

    const scratch = try gpa.alloc(f32, bt.numel());
    defer gpa.free(scratch);
    const dense = try bt.toContiguous(scratch);
    try std.testing.expect(dense.isContiguous());

    var cbuf: [4]f32 = undefined;
    _ = try matmul(a, dense, &cbuf);

    // b^T is [[7,10],[8,11],[9,12]], so row 0 of the answer is
    // 1*7 + 2*8 + 3*9 = 50 and 1*10 + 2*11 + 3*12 = 68
    try std.testing.expectEqualSlices(f32, &.{ 50, 68, 122, 167 }, &cbuf);
}

// Cross-check against PyTorch. The inputs are small integers held in f32,
// chosen so every product and partial sum is an exact integer far below
// 2^24, which makes the whole matmul exact. So this compares with ZERO
// tolerance: no `approxEq`, no 1e-4. A tolerance belongs in the forward
// pass, where 768 additions happen in an order nobody controls.
//
// The expected values come from `ref/matmul_check.py`, saved in
// `ref/matmul_check_output.txt`. Regenerate with:
//     cd ref && ./.venv/bin/python -I matmul_check.py
test "matmul: agrees with pytorch, exactly" {
    const gpa = std.testing.allocator;

    const Case = struct {
        name: []const u8,
        m: usize,
        k: usize,
        n: usize,
        spots: []const struct { usize, f32 },
        sum: f32,
        abs_sum: f32,
    };

    const cases = [_]Case{
        .{
            .name = "small",
            .m = 2,
            .k = 3,
            .n = 2,
            .spots = &.{ .{ 0, 4 }, .{ 1, 3 }, .{ 2, 4 }, .{ 3, -3 } },
            .sum = 8,
            .abs_sum = 14,
        },
        .{
            .name = "tall",
            .m = 64,
            .k = 768,
            .n = 8,
            .spots = &.{ .{ 0, -4 }, .{ 1, 1 }, .{ 8, 0 }, .{ 256, -2 }, .{ 511, -4 } },
            .sum = -7,
            .abs_sum = 1501,
        },
        .{
            .name = "gpt2 qkv, 16 tokens",
            .m = 16,
            .k = 768,
            .n = 2304,
            .spots = &.{ .{ 0, 3 }, .{ 1, -2 }, .{ 2304, 1 }, .{ 18432, 1 }, .{ 36863, -2 } },
            .sum = -10,
            .abs_sum = 112414,
        },
    };

    for (cases) |c| {
        const a_buf = try gpa.alloc(f32, c.m * c.k);
        defer gpa.free(a_buf);
        const b_buf = try gpa.alloc(f32, c.k * c.n);
        defer gpa.free(b_buf);
        const c_buf = try gpa.alloc(f32, c.m * c.n);
        defer gpa.free(c_buf);

        // the same two formulas the python script uses
        for (a_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) - 3;
        for (b_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) - 2;

        const a = try Tensor.init(a_buf, &.{ c.m, c.k });
        const b = try Tensor.init(b_buf, &.{ c.k, c.n });
        _ = try matmul(a, b, c_buf);

        for (c.spots) |spot| {
            const idx, const want = spot;
            try std.testing.expectEqual(want, c_buf[idx]);
        }

        // the spot checks catch a wrong element. the sums catch any indexing
        // error that merely permutes the output, which spot checks can miss.
        var sum: f32 = 0;
        var abs_sum: f32 = 0;
        for (c_buf) |v| {
            sum += v;
            abs_sum += @abs(v);
        }
        try std.testing.expectEqual(c.sum, sum);
        try std.testing.expectEqual(c.abs_sum, abs_sum);
    }
}

test "matmulT: the case you can check on paper" {
    //  [ 1 2 3 ]   [ 1  4  7 10 ]     [ 14 32  50  68 ]
    //  [ 4 5 6 ] @ [ 2  5  8 11 ]  =  [ 32 77 122 167 ]
    //              [ 3  6  9 12 ]
    // b is stored as (4,3) rows, so row j of b is the column j above.
    // 4*1 + 5*2 + 6*3 = 32
    var abuf = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var bbuf = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var cbuf: [8]f32 = undefined;

    const a = try Tensor.init(&abuf, &.{ 2, 3 });
    const b = try Tensor.init(&bbuf, &.{ 4, 3 });
    const c = try matmulT(a, b, &cbuf);

    try std.testing.expectEqualSlices(f32, &.{ 14, 32, 50, 68, 32, 77, 122, 167 }, &cbuf);
    try std.testing.expectEqual([4]u64{ 2, 4, 1, 1 }, c.shape);
    try std.testing.expectEqual([4]u64{ 4, 1, 0, 0 }, c.strides);
    try std.testing.expectEqual(@as(f32, 122), c.at(.{ 1, 2 }));
}

test "matmulT: it is b transposed, not b" {
    // square operands, so both readings typecheck and only the numbers tell.
    //   a @ b^T = [ 17 23 ]        a @ b = [ 19 22 ]
    //             [ 39 53 ]                [ 43 50 ]
    // all four slots differ, so reading b the wrong way cannot hide anywhere.
    var abuf = [_]f32{ 1, 2, 3, 4 };
    var bbuf = [_]f32{ 5, 6, 7, 8 };
    var cbuf: [4]f32 = undefined;
    const a = try Tensor.init(&abuf, &.{ 2, 2 });
    const b = try Tensor.init(&bbuf, &.{ 2, 2 });

    _ = try matmulT(a, b, &cbuf);
    try std.testing.expectEqualSlices(f32, &.{ 17, 23, 39, 53 }, &cbuf);

    var mm: [4]f32 = undefined;
    _ = try matmul(a, b, &mm);
    try std.testing.expectEqualSlices(f32, &.{ 19, 22, 43, 50 }, &mm);
}

test "matmulT: dst is M by N, and N is b's rows" {
    // the whole point of the op: K and N differ, so an M*K sized dst is wrong.
    // M is 1 here, which is also the decode case, one token against the vocab.
    var abuf = [_]f32{ 1, 1, 1, 1 }; // (1,4)
    var bbuf = [_]f32{ 1, 0, 0, 0, 0, 1, 0, 0, 2, 2, 2, 2 }; // (3,4)
    const a = try Tensor.init(&abuf, &.{ 1, 4 });
    const b = try Tensor.init(&bbuf, &.{ 3, 4 });

    var right: [3]f32 = undefined;
    const c = try matmulT(a, b, &right);
    try std.testing.expectEqualSlices(f32, &.{ 1, 1, 8 }, &right);
    try std.testing.expectEqual([4]u64{ 1, 3, 1, 1 }, c.shape);

    // M*K, the shape a guard reading b's columns would have demanded
    var wrong: [4]f32 = undefined;
    try std.testing.expectError(TensorError.ShapeMismatch, matmulT(a, b, &wrong));
}

test "matmulT: agrees with matmul once b is materialised transposed" {
    // the two routes to the same answer. matmulT skips the copy, which at the
    // unembedding is 154 mb of it.
    const gpa = std.testing.allocator;
    var abuf = [_]f32{ 1, 2, 3, 4, 5, 6 }; // (2,3)
    var bbuf = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }; // (4,3)

    const a = try Tensor.init(&abuf, &.{ 2, 3 });
    const b = try Tensor.init(&bbuf, &.{ 4, 3 });

    const bt = try b.transpose(); // (3,4) view, strides (1,3)
    const flat = try gpa.alloc(f32, bt.numel());
    defer gpa.free(flat);
    const bt_dense = try bt.toContiguous(flat);

    var slow: [8]f32 = undefined;
    var fast: [8]f32 = undefined;
    _ = try matmul(a, bt_dense, &slow);
    _ = try matmulT(a, b, &fast);

    // small integers, so the two summation orders round identically
    try std.testing.expectEqualSlices(f32, &slow, &fast);
}

test "matmulT: K past the unroll width, with a tail" {
    // 19 = 16 + 3: one full group through the wide path, three through the
    // tail. every other matmulT test has K < 16 and never enters the wide path
    var abuf = [_]f32{ -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4 }; // (2,19)
    var bbuf = [_]f32{ 3, -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0 }; // (4,19)

    const a = try Tensor.init(&abuf, &.{ 2, 19 });
    const b = try Tensor.init(&bbuf, &.{ 4, 19 });

    var got: [8]f32 = undefined;
    _ = try matmulT(a, b, &got);

    // small integers, so every summation order rounds identically
    const want = [_]f32{ -98, -94, -79, -31, -76, -97, -96, -73 };
    try std.testing.expectEqualSlices(f32, &want, &got);
}

test "matmul: N past the unroll width, with a tail" {
    // matmul's inner loop walks N, not K, so N is the dimension that a wide
    // path would unroll. 19 leaves a tail whatever the width
    var abuf = [_]f32{ 0, -4, 3, -1, -5, 2 }; // (2,3)
    var bbuf = [_]f32{ -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4 }; // (3,19)

    const a = try Tensor.init(&abuf, &.{ 2, 3 });
    const b = try Tensor.init(&bbuf, &.{ 3, 19 });

    var got: [38]f32 = undefined;
    _ = try matmul(a, b, &got);

    const want = [_]f32{ 5, -35, 2, 6, -1, 3, 7, 0, 4, 8, 1, 5, -35, 2, 6, -1, 3, 7, 0, 11, -39, -1, 15, -13, 3, 19, -9, 7, 12, -5, 11, -39, -1, 15, -13, 3, 19, -9 };
    try std.testing.expectEqualSlices(f32, &want, &got);
}

test "matmul: the pooled path is bit identical to the serial one" {
    const M = 2;
    const K = 3;
    const N = 101; // prime, so every thread count leaves a remainder
    var abuf: [M * K]f32 = undefined;
    var bbuf: [K * N]f32 = undefined;
    for (&abuf, 0..) |*x, i| x.* = @floatFromInt((i * 5) % 9);
    for (&bbuf, 0..) |*x, i| x.* = @floatFromInt((i * 13) % 19);
    const a = try Tensor.init(&abuf, &.{ M, K });
    const b = try Tensor.init(&bbuf, &.{ K, N });

    var want: [M * N]f32 = @splat(0);
    _ = try matmul(a, b, &want);

    var serial: [M * N]f32 = @splat(-1);
    _ = try matmulPool(a, b, &serial, null);
    try std.testing.expectEqualSlices(f32, &want, &serial);

    for ([_]usize{ 1, 2, 3, 4, 5, 8 }) |n| {
        const pool = try Pool.init(std.testing.allocator, n);
        defer pool.deinit();
        // -1, not 0: a strip nobody zeroed shows up instead of passing for a sum
        var got: [M * N]f32 = @splat(-1);
        _ = try matmulPool(a, b, &got, pool);
        try std.testing.expectEqualSlices(f32, &want, &got);
    }
}

test "matmul: one row takes the k-split, close but not identical" {
    const M = 1;
    const K = 101; // prime, so every thread count leaves a remainder in k too
    const N = 97;
    var abuf: [M * K]f32 = undefined;
    var bbuf: [K * N]f32 = undefined;
    for (&abuf, 0..) |*x, i| x.* = @as(f32, @floatFromInt((i * 5) % 9)) * 0.1 - 0.4;
    for (&bbuf, 0..) |*x, i| x.* = @as(f32, @floatFromInt((i * 13) % 19)) * 0.1 - 0.9;
    const a = try Tensor.init(&abuf, &.{ M, K });
    const b = try Tensor.init(&bbuf, &.{ K, N });

    var want: [M * N]f32 = @splat(0);
    _ = try matmul(a, b, &want);
    var scale: f32 = 0;
    for (want) |w| scale = @max(scale, @abs(w));

    for ([_]usize{ 1, 2, 3, 4, 5, 8 }) |n| {
        const pool = try Pool.init(std.testing.allocator, n);
        defer pool.deinit();
        // -1, not 0: a column nobody reduced shows up instead of passing for a sum
        var got: [M * N]f32 = @splat(-1);
        _ = try matmulPool(a, b, &got, pool);
        for (got, want) |g, w| try std.testing.expect(@abs(g - w) / scale < 1e-5);
    }
}

test "matmul: the k-split scratch survives a shrinking N" {
    // one pool, two shapes: the second call must not reuse the first N's length
    const pool = try Pool.init(std.testing.allocator, 4);
    defer pool.deinit();
    inline for ([_][2]usize{ .{ 3, 64 }, .{ 3, 16 }, .{ 3, 64 } }) |kn| {
        const K = kn[0];
        const N = kn[1];
        var abuf: [K]f32 = @splat(1);
        var bbuf: [K * N]f32 = @splat(2);
        const a = try Tensor.init(&abuf, &.{ 1, K });
        const b = try Tensor.init(&bbuf, &.{ K, N });
        var got: [N]f32 = @splat(-1);
        _ = try matmulPool(a, b, &got, pool);
        for (got) |g| try std.testing.expectEqual(@as(f32, 6), g);
    }
}

test "matmulT: the pooled path is bit identical to the serial one" {
    const M = 2;
    const K = 19;
    const N = 101; // prime, so every thread count leaves a remainder
    var abuf: [M * K]f32 = undefined;
    var bbuf: [N * K]f32 = undefined;
    for (&abuf, 0..) |*x, i| x.* = @floatFromInt((i * 7) % 13);
    for (&bbuf, 0..) |*x, i| x.* = @floatFromInt((i * 11) % 17);
    const a = try Tensor.init(&abuf, &.{ M, K });
    const b = try Tensor.init(&bbuf, &.{ N, K });

    var want: [M * N]f32 = @splat(0);
    _ = try matmulT(a, b, &want);

    var serial: [M * N]f32 = @splat(0);
    _ = try matmulTPool(a, b, &serial, null);
    try std.testing.expectEqualSlices(f32, &want, &serial);

    for ([_]usize{ 1, 2, 3, 4, 5, 8 }) |n| {
        const pool = try Pool.init(std.testing.allocator, n);
        defer pool.deinit();
        var got: [M * N]f32 = @splat(0);
        _ = try matmulTPool(a, b, &got, pool);
        // the split changes which thread computes a column, never how, so exact
        try std.testing.expectEqualSlices(f32, &want, &got);
    }
}

test "matmulT: rejects bad operands" {
    // rank, contiguity, inner dimensions, dst length, same order as matmul
    var abuf = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var bbuf = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var cbuf: [8]f32 = undefined;
    const a = try Tensor.init(&abuf, &.{ 2, 3 });
    const b = try Tensor.init(&bbuf, &.{ 4, 3 });

    const v = try Tensor.init(&abuf, &.{6});
    try std.testing.expectError(TensorError.NotAMatrix, matmulT(v, b, &cbuf));
    try std.testing.expectError(TensorError.NotAMatrix, matmulT(a, v, &cbuf));

    const tr = try a.transpose();
    try std.testing.expectError(TensorError.NotContiguous, matmulT(tr, b, &cbuf));

    // (2,3) and (3,2): legal for matmul, wrong for this op. b's columns is 2
    var sq = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const b32 = try Tensor.init(&sq, &.{ 3, 2 });
    try std.testing.expectError(TensorError.InnerDimensionMismatch, matmulT(a, b32, &cbuf));

    var small: [4]f32 = undefined;
    try std.testing.expectError(TensorError.ShapeMismatch, matmulT(a, b, &small));
}

test "argmax: the index, not the value" {
    var buf = [_]f32{ 3.1, 9.7, 2.0, 5.4 };
    const row = try Tensor.init(&buf, &.{4});
    try std.testing.expectEqual(@as(u64, 1), try argmax(row));
}

test "argmax: every logit is negative, which is the only kind there is" {
    // gpt-2's real logits after 'the cat sat'. nothing here is above zero, so
    // an incumbent seeded with 0 instead of row.data[0] beats the whole row
    // and the function always answers 0.
    var buf = [_]f32{ -99.21, -90.13, -91.32, -90.80, -94.40 };
    const row = try Tensor.init(&buf, &.{5});
    try std.testing.expectEqual(@as(u64, 1), try argmax(row));
}

test "argmax: a tie goes to the lowest index, like pytorch" {
    // > and not >=. with >= the incumbent is replaced by every equal value
    // and the answer walks to the end of the row.
    var all_same = [_]f32{ 7, 7, 7, 7 };
    const flat = try Tensor.init(&all_same, &.{4});
    try std.testing.expectEqual(@as(u64, 0), try argmax(flat));

    var two_peaks = [_]f32{ 1, 8, 3, 8, 2 };
    const tied = try Tensor.init(&two_peaks, &.{5});
    try std.testing.expectEqual(@as(u64, 1), try argmax(tied));
}

test "argmax: the maximum at either end of the row" {
    // the loop runs 1..n. one off at the top misses the last slot, and
    // forgetting the incumbent at index 0 misses the first.
    var at_end = [_]f32{ 1, 2, 3, 99 };
    try std.testing.expectEqual(@as(u64, 3), try argmax(try Tensor.init(&at_end, &.{4})));

    var at_start = [_]f32{ 99, 2, 3, 1 };
    try std.testing.expectEqual(@as(u64, 0), try argmax(try Tensor.init(&at_start, &.{4})));

    var alone = [_]f32{42};
    try std.testing.expectEqual(@as(u64, 0), try argmax(try Tensor.init(&alone, &.{1})));
}

test "argmax: a smaller value after the maximum does not steal it" {
    // if the loop moves arg_best without moving best, every later value is
    // still compared against data[0] and the last one above it wins.
    var buf = [_]f32{ 1, 50, 3, 4 };
    const row = try Tensor.init(&buf, &.{4});
    try std.testing.expectEqual(@as(u64, 1), try argmax(row));
}

test "argmax: a nan never wins, and at index 0 it takes the row with it" {
    // every comparison against nan is false, so nan is skipped silently.
    // pinned because a nan in the logits means something upstream exploded
    // and this op will not say so.
    const nan = std.math.nan(f32);
    var late = [_]f32{ 1, nan, 5, 2 };
    try std.testing.expectEqual(@as(u64, 2), try argmax(try Tensor.init(&late, &.{4})));

    // nan is the incumbent, nothing can beat it, so the answer is 0
    var first = [_]f32{ nan, 1, 5, 2 };
    try std.testing.expectEqual(@as(u64, 0), try argmax(try Tensor.init(&first, &.{4})));
}

test "argmax: guards" {
    // rank, then length, then contiguity: a test reaches guard N by
    // satisfying 1 through N-1
    var buf = [_]f32{ 1, 2, 3, 4 };

    const matrix = try Tensor.init(&buf, &.{ 2, 2 });
    try std.testing.expectError(TensorError.NotAVector, argmax(matrix));

    var nothing = [_]f32{};
    const empty = try Tensor.init(&nothing, &.{0});
    try std.testing.expectError(TensorError.ZeroLengthDimension, argmax(empty));

    // rank 1 with a stride of 2: every other element, so data is not a row
    const strided = Tensor{
        .data = &buf,
        .shape = .{ 2, 1, 1, 1 },
        .strides = .{ 2, 0, 0, 0 },
        .rank = 1,
    };
    try std.testing.expectError(TensorError.NotContiguous, argmax(strided));
}

test "layernorm: hand checkable, and each row stands alone" {
    // Row 1 is row 0 times ten. LayerNorm removes the mean and divides by the
    // spread, so scaling a row changes nothing: both rows must come out the
    // same. A global mean over all eight values would be 13.75 and neither
    // row would land near these numbers.
    //
    //   row 0 = [1,2,3,4]  mu = 2.5  var = 1.25  1/sqrt(1.25+1e-5) = 0.894423
    //   (1 - 2.5) * 0.894423 = -1.341635
    var xbuf = [_]f32{ 1, 2, 3, 4, 10, 20, 30, 40 };
    var gbuf = [_]f32{ 1, 1, 1, 1 };
    var bbuf = [_]f32{ 0, 0, 0, 0 };
    var dst: [8]f32 = undefined;

    const x = try Tensor.init(&xbuf, &.{ 2, 4 });
    const g = try Tensor.init(&gbuf, &.{4});
    const b = try Tensor.init(&bbuf, &.{4});
    const y = try layernorm(x, g, b, 1e-5, &dst);

    try std.testing.expectEqual([4]u64{ 2, 4, 1, 1 }, y.shape);

    const want = [_]f32{ -1.34163547, -0.447211802, 0.447211802, 1.34163547 };
    for (want, 0..) |w, c| {
        try std.testing.expectApproxEqAbs(w, dst[c], 1e-6);
        // Row 1 differs slightly because eps weighs more against a variance of
        // 1.25 than against one of 125, so it needs a looser bound.
        try std.testing.expectApproxEqAbs(w, dst[4 + c], 1e-5);
    }
}

test "layernorm: the normalised row has mean 0 and variance 1" {
    // The property that makes it a norm, checked on data with no round numbers
    // in it. With gamma = 1 and beta = 0 the output row must be centred and
    // unit variance, whatever went in.
    var xbuf = [_]f32{ -3.5, 0.25, 11, 0.0, -0.125, 7.75 };
    var gbuf = [_]f32{ 1, 1, 1, 1, 1, 1 };
    var bbuf = [_]f32{ 0, 0, 0, 0, 0, 0 };
    var dst: [6]f32 = undefined;

    const x = try Tensor.init(&xbuf, &.{ 1, 6 });
    const g = try Tensor.init(&gbuf, &.{6});
    const b = try Tensor.init(&bbuf, &.{6});
    _ = try layernorm(x, g, b, 0, &dst);

    var mean: f64 = 0;
    for (dst) |v| mean += v;
    mean /= 6;

    var vari: f64 = 0;
    for (dst) |v| vari += (v - mean) * (v - mean);
    vari /= 6;

    try std.testing.expectApproxEqAbs(@as(f64, 0), mean, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1), vari, 1e-6);
}

test "layernorm: gamma scales and beta shifts, per column" {
    // gamma and beta are indexed by column, not by row, so a wrong index here
    // would still produce plausible looking numbers. Negative and fractional
    // values catch a swapped multiply and add.
    var xbuf = [_]f32{ 1, 2, 3, 4 };
    var gbuf = [_]f32{ 2, -1, 0.5, 3 };
    var bbuf = [_]f32{ 1, 0, -2, 0.25 };
    var dst: [4]f32 = undefined;

    const x = try Tensor.init(&xbuf, &.{ 1, 4 });
    const g = try Tensor.init(&gbuf, &.{4});
    const b = try Tensor.init(&bbuf, &.{4});
    _ = try layernorm(x, g, b, 1e-5, &dst);

    const want = [_]f32{ -1.68327081, 0.447211802, -1.77639413, 4.27490616 };
    for (want, 0..) |w, c| {
        try std.testing.expectApproxEqAbs(w, dst[c], 1e-6);
    }
}

test "layernorm: guards" {
    var xbuf = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var gbuf = [_]f32{ 1, 1, 1 };
    var bbuf = [_]f32{ 0, 0, 0 };
    var dst: [6]f32 = undefined;

    const x = try Tensor.init(&xbuf, &.{ 2, 3 });
    const g = try Tensor.init(&gbuf, &.{3});
    const b = try Tensor.init(&bbuf, &.{3});

    const g2d = try Tensor.init(&gbuf, &.{ 3, 1 });
    try std.testing.expectError(TensorError.NotAVector, layernorm(x, g2d, b, 1e-5, &dst));
    try std.testing.expectError(TensorError.NotAVector, layernorm(x, g, g2d, 1e-5, &dst));

    var short = [_]f32{ 1, 1 };
    const g_short = try Tensor.init(&short, &.{2});
    try std.testing.expectError(TensorError.ShapeMismatch, layernorm(x, g_short, b, 1e-5, &dst));

    var too_small: [3]f32 = undefined;
    try std.testing.expectError(TensorError.ShapeMismatch, layernorm(x, g, b, 1e-5, &too_small));

    // A transposed view: the last stride is not 1, so walking data flat would
    // read the wrong elements.
    const tr = try x.transpose();
    var six: [6]f32 = undefined;
    const g2 = try Tensor.init(&short, &.{2});
    const b2 = try Tensor.init(&short, &.{2});
    try std.testing.expectError(TensorError.NotContiguous, layernorm(tr, g2, b2, 1e-5, &six));
}

test "layernorm: rows do not borrow each other's statistics" {
    // The test above uses rows that are scalar multiples of each other, so it
    // cannot see a kernel that reads row 0 every iteration. These two rows
    // share a mean and a variance but not an order, so row 1 must come out
    // reversed, not repeated.
    var xbuf = [_]f32{ 1, 2, 3, 4, 4, 3, 2, 1 };
    var gbuf = [_]f32{ 1, 1, 1, 1 };
    var bbuf = [_]f32{ 0, 0, 0, 0 };
    var dst: [8]f32 = undefined;

    const x = try Tensor.init(&xbuf, &.{ 2, 4 });
    const g = try Tensor.init(&gbuf, &.{4});
    const b = try Tensor.init(&bbuf, &.{4});
    _ = try layernorm(x, g, b, 1e-5, &dst);

    const want = [_]f32{ -1.34163547, -0.447211802, 0.447211802, 1.34163547 };
    for (want, 0..) |w, c| {
        try std.testing.expectApproxEqAbs(w, dst[c], 1e-6);
        try std.testing.expectApproxEqAbs(w, dst[7 - c], 1e-6);
    }
}

test "layernorm: rank 3 is the same rows as rank 2" {
    // Six values, three wide. As (2,3) that is two rows; as (1,2,3) it is
    // still two rows, because only the last dimension decides. The leading
    // dimensions say how many rows there are, never where one starts.
    const vals = [_]f32{ 1, 2, 4, -3, 0.5, 11 };
    var gbuf = [_]f32{ 2, -1, 0.5 };
    var bbuf = [_]f32{ 0.25, 0, -1 };
    const g = try Tensor.init(&gbuf, &.{3});
    const b = try Tensor.init(&bbuf, &.{3});

    const shapes = [_][]const u64{ &.{ 2, 3 }, &.{ 1, 2, 3 }, &.{ 2, 1, 3 }, &.{ 1, 1, 2, 3 } };
    var first: [6]f32 = undefined;
    for (shapes, 0..) |shape, s| {
        var xbuf = vals;
        var dst: [6]f32 = undefined;
        const x = try Tensor.init(&xbuf, shape);
        const y = try layernorm(x, g, b, 1e-5, &dst);

        try std.testing.expectEqualSlices(u64, shape, y.shape[0..y.rank]);
        if (s == 0) first = dst else try std.testing.expectEqualSlices(f32, &first, &dst);
    }
}

test "softmax: head 0 of the trace, mask included" {
    // ref/trace_output.txt stage 6 going in, stage 7 coming out, head 0.
    // The -inf entries are the causal mask: @exp(-inf) is exactly 0, so they
    // get probability zero with no special case in the kernel.
    const ninf = -std.math.inf(f32);
    var xbuf = [_]f32{
        -0.618140042, ninf,         ninf,
        1.16505706,   0.166730031,  ninf,
        0.72496593,   -0.508539796, 0.507682264,
    };
    var dst: [9]f32 = undefined;

    const x = try Tensor.init(&xbuf, &.{ 3, 3 });
    const y = try softmax(x, &dst);

    try std.testing.expectEqual([4]u64{ 3, 3, 1, 1 }, y.shape);
    const want = [_]f32{
        1,           0,           0,
        0.73072952,  0.26927048,  0,
        0.477105767, 0.138966441, 0.383927822,
    };
    for (want, 0..) |w, i| try std.testing.expectApproxEqAbs(w, dst[i], 1e-7);

    // every row is a distribution
    for (0..3) |r| {
        const s = dst[r * 3] + dst[r * 3 + 1] + dst[r * 3 + 2];
        try std.testing.expectApproxEqAbs(@as(f32, 1), s, 1e-6);
    }
}

test "softmax: shifting the input by a constant changes nothing" {
    // exp(x-c)/sum(exp(x-c)) cancels the e^-c, so [1,2,3] and [100,101,102]
    // must give the same answer bit for bit. Without the max subtraction the
    // second one is exp(100) three times, which is inf in f32, and inf/inf is
    // NaN. This is the test that fails if someone deletes the max pass.
    var lo = [_]f32{ 1, 2, 3 };
    var hi = [_]f32{ 100, 101, 102 };
    var dlo: [3]f32 = undefined;
    var dhi: [3]f32 = undefined;

    _ = try softmax(try Tensor.init(&lo, &.{3}), &dlo);
    _ = try softmax(try Tensor.init(&hi, &.{3}), &dhi);

    try std.testing.expectEqualSlices(f32, &dlo, &dhi);
    try std.testing.expectEqualSlices(f32, &.{ 0.0900305733, 0.244728476, 0.665240943 }, &dhi);
    for (dhi) |v| try std.testing.expect(!std.math.isNan(v));

    // a row of one is a distribution of one
    var one = [_]f32{42};
    var done: [1]f32 = undefined;
    _ = try softmax(try Tensor.init(&one, &.{1}), &done);
    try std.testing.expectEqual(@as(f32, 1), done[0]);
}

test "softmax: rows of a rank 3 block do not see each other" {
    // The shape attention hands over: 2 heads of a 3x3 score matrix, so six
    // independent rows of three. Head 0 holds the trace values and head 1
    // holds something else entirely; head 0's answer must be unchanged.
    const ninf = -std.math.inf(f32);
    var xbuf = [_]f32{
        // head 0, the trace
        -0.618140042, ninf,         ninf,
        1.16505706,   0.166730031,  ninf,
        0.72496593,   -0.508539796, 0.507682264,
        // head 1, unrelated
        50,           -50,          0,
        -1,           -1,           -1,
        0,            100,          -100,
    };
    var dst: [18]f32 = undefined;

    const x = try Tensor.init(&xbuf, &.{ 2, 3, 3 });
    const y = try softmax(x, &dst);

    try std.testing.expectEqual(@as(u8, 3), y.rank);
    try std.testing.expectEqualSlices(u64, &.{ 2, 3, 3 }, y.shape[0..3]);

    // head 0 is untouched by head 1
    const want0 = [_]f32{
        1,           0,           0,
        0.73072952,  0.26927048,  0,
        0.477105767, 0.138966441, 0.383927822,
    };
    for (want0, 0..) |w, i| try std.testing.expectApproxEqAbs(w, dst[i], 1e-7);

    // all six rows are distributions, head 1's included
    for (0..6) |r| {
        const s = dst[r * 3] + dst[r * 3 + 1] + dst[r * 3 + 2];
        try std.testing.expectApproxEqAbs(@as(f32, 1), s, 1e-6);
    }

    // head 1 row 1 is three equal scores, so three equal thirds
    for (dst[12..15]) |v| try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 3.0), v, 1e-7);
}

test "softmax: guards" {
    var xbuf = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var dst: [6]f32 = undefined;
    const x = try Tensor.init(&xbuf, &.{ 2, 3 });

    var too_small: [5]f32 = undefined;
    try std.testing.expectError(TensorError.ShapeMismatch, softmax(x, &too_small));

    const tr = try x.transpose();
    try std.testing.expectError(TensorError.NotContiguous, softmax(tr, &dst));
}

test "addBias: the same bias lands in every row" {
    // Asymmetric on purpose. A kernel that wrote acc[c] instead of
    // acc[base + c] would bias row 0 twice and leave row 1 alone; one that
    // read bias.data[r] would give 11 12 13 / 24 25 26. Both die here.
    var bbuf = [_]f32{ 10, 20, 30 };
    const bias = try Tensor.init(&bbuf, &.{3});
    var acc = [_]f32{ 1, 2, 3, 4, 5, 6 };

    try addBias(bias, &acc);
    try std.testing.expectEqualSlices(f32, &.{ 11, 22, 33, 14, 25, 36 }, &acc);

    // and the bias itself is read only
    try std.testing.expectEqualSlices(f32, &.{ 10, 20, 30 }, &bbuf);
}

test "addBias: it adds into what matmul left behind" {
    // The op is in place, so the matmul output has to survive. Calling twice
    // must land on 21 42 63, not back on 11 22 33.
    var bbuf = [_]f32{ 10, 20, 30 };
    const bias = try Tensor.init(&bbuf, &.{3});
    var acc = [_]f32{ 1, 2, 3 };

    try addBias(bias, &acc);
    try addBias(bias, &acc);
    try std.testing.expectEqualSlices(f32, &.{ 21, 42, 63 }, &acc);
}

test "addBias: the row count comes from the bias, not from a shape" {
    // acc is a bare slice, so row_len is the bias length and the row count
    // falls out of the division. 12 slots over a bias of 3 is four rows,
    // whatever rank the caller thinks it has: (4,3), (2,2,3), (1,4,3).
    var bbuf = [_]f32{ 1, 2, 3 };
    const bias = try Tensor.init(&bbuf, &.{3});
    var acc: [12]f32 = @splat(0);

    try addBias(bias, &acc);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3 }, &acc);
}

test "addBias: guards" {
    var acc: [6]f32 = @splat(0);
    var bbuf = [_]f32{ 1, 2, 3 };

    // a matrix is not a bias vector
    const mat = try Tensor.init(&bbuf, &.{ 1, 3 });
    try std.testing.expectError(TensorError.NotAVector, addBias(mat, &acc));

    // 6 slots do not divide into rows of 4, so the caller has the wrong bias
    var wrong = [_]f32{ 1, 2, 3, 4 };
    const four = try Tensor.init(&wrong, &.{4});
    try std.testing.expectError(TensorError.ShapeMismatch, addBias(four, &acc));

    // a zero length bias: the modulo below it would trap, not return
    const empty: []const f32 = &.{};
    const none = try Tensor.init(empty, &.{0});
    try std.testing.expectError(TensorError.ZeroLengthDimension, addBias(none, &acc));
}

test "the row ops refuse a zero length row instead of dividing by it" {
    // A legal tensor can have a dimension of 0: ZeroDimensions is about rank,
    // and init only checks that data.len matches the shape product, which is
    // 0 == 0 here. Every row op divides by that length to find its row count.
    const empty: []const f32 = &.{};
    const x = try Tensor.init(empty, &.{ 2, 0 });
    const vec = try Tensor.init(empty, &.{0});
    var dst = [_]f32{};

    try std.testing.expectError(
        TensorError.ZeroLengthDimension,
        layernorm(x, vec, vec, 1e-5, &dst),
    );
    try std.testing.expectError(TensorError.ZeroLengthDimension, softmax(x, &dst));
    try std.testing.expectError(TensorError.ZeroLengthDimension, addBias(vec, &dst));
}

test "expVec: within 2.5 ulp of std.math.exp across the clamped range" {
    // the bit trick has no brakes, so the clamp is the contract: anything past
    // +-80 must come back as the edge, not as a wrapped sign bit.
    const far: V = .{ -1000, -81, 81, 1000 };
    const edge: V = .{ -80, -80, 80, 80 };
    const a = expVec(far);
    const b = expVec(edge);
    // a vector index must be comptime-known, so inline for, not for
    inline for (0..4) |i| try std.testing.expectEqual(b[i], a[i]);

    // f32 eps is 1.19e-7, so 3e-7 is 2.5 ulp. a tighter bound would ask for more
    // precision than the format holds, whatever the polynomial does.
    var worst: f64 = 0;
    var at: f32 = 0;
    var x: f32 = -80;
    while (x <= 80) : (x += 0.0137) {
        const got = expVec(@splat(x))[0];
        const want = @exp(@as(f64, x));
        const rel = @abs(@as(f64, got) - want) / want;
        if (rel > worst) {
            worst = rel;
            at = x;
        }
    }
    std.debug.print("\n  expVec vs exp over -80..80: worst rel {d:.10} at x = {d:.3}\n", .{ worst, at });
    try std.testing.expect(worst < 3e-7);

    // exp(0) must be exactly 1, because gelu's denominator leans on it
    try std.testing.expectEqual(@as(f32, 1.0), expVec(@splat(0))[0]);

    // all four lanes independent, no cross-lane leakage
    const mixed: V = .{ -3.5, 0, 1, 7.25 };
    const out = expVec(mixed);
    inline for (.{ -3.5, 0.0, 1.0, 7.25 }, 0..) |xv, i| {
        try std.testing.expectApproxEqRel(@as(f32, @floatCast(@exp(@as(f64, xv)))), out[i], 3e-7);
    }
}

test "gelu: the stage 12 to 13 transition" {
    // Straight out of ref/trace_output.txt: the first four values of c_fc's
    // output going in, the first four of stage 13 coming out. 1e-6, not exact:
    // PyTorch computes this through libm tanh and we compute it through exp, so
    // the two round differently in the last two digits. At index 2 ours is the
    // closer of the pair to the f64 answer, by 20x. The erf form is 2.1e-4 away
    // at indices 1 to 3, so this still rejects it; index 0 never discriminated.
    var xbuf = [_]f32{ 0.103917, -2.684440, -3.143158, -2.129766 };
    var dst: [4]f32 = undefined;

    const x = try Tensor.init(&xbuf, &.{4});
    const y = try gelu(x, &dst);

    try std.testing.expectEqual([4]u64{ 4, 1, 1, 1 }, y.shape);
    const want = [4]f32{ 0.0562587976, -0.00927837472, -0.00227223593, -0.0351351015 };
    for (want, dst) |w, g| try std.testing.expectApproxEqAbs(w, g, 1e-6);
}

test "gelu: it is the tanh form, not the erf form" {
    // GPT-2's config.json says gelu_new, the tanh approximation, and the
    // weights were trained against it. The exact erf definition agrees to
    // three decimals everywhere, so swapping it in produces plausible logits
    // and subtly wrong text. This is where the two forms differ most.
    //
    //   x = -2.6989    tanh  -0.00891476497     <- what GPT-2 wants
    //                  erf   -0.00938811619     off by 4.7e-4
    //                  no x^3 term  -0.0358875729
    var xbuf = [_]f32{-2.6989};
    var dst: [1]f32 = undefined;

    const x = try Tensor.init(&xbuf, &.{1});
    _ = try gelu(x, &dst);

    // 1e-6, not 1e-9: the exp route rounds 6.5e-9 away from PyTorch's tanh route,
    // and 1e-6 is still 473x tighter than the erf gap this test exists to catch
    try std.testing.expectApproxEqAbs(@as(f32, -0.00891476497), dst[0], 1e-6);
    // and far enough from the other two that neither could pass this
    try std.testing.expect(@abs(dst[0] - -0.00938811619) > 4e-4);
    try std.testing.expect(@abs(dst[0] - -0.0358875729) > 1e-2);
}

test "gelu: elementwise, so the shape is irrelevant" {
    // Unlike layernorm, gelu reads no statistics off a row. The same eight
    // numbers must come out the same whether they are a vector, a matrix or a
    // rank 4 block, which is why the op needs no rank guard.
    const vals = [_]f32{ -3, -1, -0.5, 0, 0.5, 1, 3, 2.5 };
    const shapes = [_][]const u64{ &.{8}, &.{ 2, 4 }, &.{ 4, 2 }, &.{ 2, 2, 2 }, &.{ 1, 2, 2, 2 } };

    var first: [8]f32 = undefined;
    for (shapes, 0..) |shape, s| {
        var xbuf = vals;
        var dst: [8]f32 = undefined;
        const x = try Tensor.init(&xbuf, shape);
        _ = try gelu(x, &dst);
        if (s == 0) first = dst else try std.testing.expectEqualSlices(f32, &first, &dst);
    }

    // the three values that need no reference: zero is exact, a large
    // positive passes through, a large negative vanishes. three elements, so
    // this is the only gelu test that exercises the scalar tail.
    var edge = [_]f32{ 0, 12, -12 };
    var dst: [3]f32 = undefined;
    const e = try Tensor.init(&edge, &.{3});
    _ = try gelu(e, &dst);
    try std.testing.expectEqual(@as(f32, 0), dst[0]);
    try std.testing.expectEqual(@as(f32, 12), dst[1]);
    // not bit-exact -0.0 any more: libm's exp used to overflow to inf here and
    // -12/inf is -0.0. expVec clamps at 80 and never makes an inf, so this is
    // -12/(1+e^80) = -2.2e-34. the next op multiplies it by weights of order 0.1.
    try std.testing.expectApproxEqAbs(@as(f32, 0), dst[2], 1e-30);
}

test "gelu: guards" {
    var xbuf = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var dst: [6]f32 = undefined;
    const x = try Tensor.init(&xbuf, &.{ 2, 3 });

    var too_small: [5]f32 = undefined;
    try std.testing.expectError(TensorError.ShapeMismatch, gelu(x, &too_small));

    const tr = try x.transpose();
    try std.testing.expectError(TensorError.NotContiguous, gelu(tr, &dst));
}

test "addInto: accumulates, and can be called again" {
    // The residual stream is one buffer added into repeatedly. Calling twice
    // with the same source must land on 7 10 13 16, not back on 4 6 8 10,
    // which is what a kernel that zeroed acc first would give.
    var acc = [_]f32{ 1, 2, 3, 4 };
    var sbuf = [_]f32{ 3, 4, 5, 6 };
    const src = try Tensor.init(&sbuf, &.{4});

    const y = try addInto(src, &acc);
    try std.testing.expectEqualSlices(f32, &.{ 4, 6, 8, 10 }, &acc);
    try std.testing.expectEqual([4]u64{ 4, 1, 1, 1 }, y.shape);

    _ = try addInto(src, &acc);
    try std.testing.expectEqualSlices(f32, &.{ 7, 10, 13, 16 }, &acc);

    // and the source is untouched, because acc is the only thing written
    try std.testing.expectEqualSlices(f32, &.{ 3, 4, 5, 6 }, &sbuf);
}

test "addInto: the returned shape comes from src, at every rank" {
    // acc is a bare slice with no shape of its own, so the tensor handed back
    // has to describe src. Both residuals in a block are (T, 768).
    const shapes = [_][]const u64{ &.{8}, &.{ 2, 4 }, &.{ 2, 2, 2 }, &.{ 1, 2, 2, 2 } };
    for (shapes) |shape| {
        var acc = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0 };
        var sbuf = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const src = try Tensor.init(&sbuf, shape);
        const y = try addInto(src, &acc);

        try std.testing.expectEqual(@as(u8, @intCast(shape.len)), y.rank);
        try std.testing.expectEqualSlices(u64, shape, y.shape[0..y.rank]);
        try std.testing.expectEqualSlices(f32, &sbuf, &acc);
    }
}

test "addInto: adding twice equals adding the double once" {
    // A property that holds for any input and needs no reference values.
    var a1 = [_]f32{ -1.5, 0.25, 7, -0.125, 3.5 };
    var a2 = a1;
    var sbuf = [_]f32{ 0.5, -2.25, 1.75, 6, -0.75 };
    var dbuf: [5]f32 = undefined;
    for (&dbuf, sbuf) |*d, v| d.* = v * 2;

    const src = try Tensor.init(&sbuf, &.{5});
    const dbl = try Tensor.init(&dbuf, &.{5});

    _ = try addInto(src, &a1);
    _ = try addInto(src, &a1);
    _ = try addInto(dbl, &a2);

    try std.testing.expectEqualSlices(f32, &a2, &a1);
}

test "addInto: guards" {
    var acc: [6]f32 = @splat(0);
    var sbuf = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const src = try Tensor.init(&sbuf, &.{ 2, 3 });

    var short: [5]f32 = @splat(0);
    try std.testing.expectError(TensorError.ShapeMismatch, addInto(src, &short));

    // a transposed view: walking src.data flat would add the wrong elements
    // to the wrong slots, silently.
    const tr = try src.transpose();
    try std.testing.expectError(TensorError.NotContiguous, addInto(tr, &acc));
}

test "q8 kernels agree with f32 on the dequantized weights" {
    const ta = std.testing;
    const K = 64;
    const N = 32;

    var ab: [K]f32 = undefined;
    for (&ab, 0..) |*p, i| p.* = @as(f32, @floatFromInt(i % 7)) * 0.3 - 1.0;
    const a = try Tensor.init(&ab, &.{ 1, K });

    var bb: [K * N]f32 = undefined;
    for (&bb, 0..) |*p, i| p.* = @as(f32, @floatFromInt(i % 23)) * 0.05 - 0.4;
    bb[100] = 3.7; // an outlier, so one group gets a wide scale

    var qs: [K * N]i8 = undefined;
    var sc: [K * N / 32]f16 = undefined;
    try quant.quantizeQ8(&bb, &qs, &sc);
    const qb = quant.Tensor{ .q = &qs, .scales = &sc, .shape = .{ K, N, 1, 1 } };

    // the answer key: the same weights, dequantized, through the f32 kernels
    var deq: [K * N]f32 = undefined;
    for (&deq, 0..) |*p, i| p.* = @as(f32, @floatFromInt(qs[i])) * @as(f32, @floatCast(sc[i / 32]));
    const bd = try Tensor.init(&deq, &.{ K, N });

    var want: [N]f32 = undefined;
    var got: [N]f32 = undefined;
    _ = try matmul(a, bd, &want);
    _ = try matmulQ8Pool(a, qb, &got, null);
    for (want, got) |w, g| try ta.expectApproxEqAbs(w, g, 1e-4);

    // the transposed form reads the same bytes with b as (N, K)
    const qbt = quant.Tensor{ .q = &qs, .scales = &sc, .shape = .{ N, K, 1, 1 } };
    const bdt = try Tensor.init(&deq, &.{ N, K });
    var wantT: [N]f32 = undefined;
    var gotT: [N]f32 = undefined;
    _ = try matmulT(a, bdt, &wantT);
    _ = try matmulQ8TPool(a, qbt, &gotT, null);
    for (wantT, gotT) |w, g| try ta.expectApproxEqAbs(w, g, 1e-4);
}
