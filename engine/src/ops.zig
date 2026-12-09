const std = @import("std");
const tensors = @import("tensors.zig");
const Tensor = tensors.Tensor;
const TensorError = tensors.TensorError;

pub fn matmul(a: Tensor, b: Tensor, dst: []f32) TensorError!Tensor {
    if (a.rank != 2 or b.rank != 2) return TensorError.NotAMatrix;
    if (a.shape[1] != b.shape[0]) return TensorError.InnerDimensionMismatch;
    if (!a.isContiguous() or !b.isContiguous()) return TensorError.NotContiguous;
    if (dst.len != a.shape[0] * b.shape[1]) return TensorError.ShapeMismatch;
    const M = a.shape[0];
    const N = b.shape[1];
    const K = a.shape[1];

    @memset(dst, 0);

    for (0..M) |i| {
        for (0..K) |k| {
            const temp = a.data[i * K + k];
            for (0..N) |j| {
                dst[i * N + j] += temp * b.data[k * N + j];
            }
        }
    }

    return tensors.Tensor.init(dst, &.{ M, N });
}

pub fn embed(wte: Tensor, wpe: Tensor, ids: []const u64, dst: []f32) TensorError!Tensor {
    if (wte.rank != 2 or wpe.rank != 2) return TensorError.NotAMatrix;
    if (wte.shape[1] != wpe.shape[1]) return TensorError.InnerDimensionMismatch;
    if (dst.len != ids.len * wte.shape[1]) return TensorError.ShapeMismatch;

    const d = wte.shape[1];

    for (ids, 0..) |id, i| {
        const tok = try wte.row(id);
        const pos = try wpe.row(i);
        for (0..d) |c| {
            dst[i * d + c] = tok.data[c] + pos.data[c];
        }
    }

    return Tensor.init(dst, &.{ ids.len, d });
}

pub fn layernorm(x: Tensor, gamma: Tensor, beta: Tensor, eps: f32, dst: []f32) TensorError!Tensor {
    if (x.rank != 2) return TensorError.NotAMatrix;
    if (gamma.rank != 1 or beta.rank != 1) return TensorError.NotAVector;
    if (!x.isContiguous()) return TensorError.NotContiguous;

    const T = x.shape[0];
    const d = x.shape[1];

    if (gamma.shape[0] != d or beta.shape[0] != d) return TensorError.ShapeMismatch;
    if (dst.len != T * d) return TensorError.ShapeMismatch;

    const dn: f64 = @floatFromInt(d);

    for (0..T) |i| {
        const r = try x.row(i);

        var sum: f64 = 0;
        for (0..d) |c| {
            sum += r.data[c];
        }
        const mu: f32 = @floatCast(sum / dn);

        sum = 0;
        for (0..d) |c| {
            const dev = r.data[c] - mu;
            sum += dev * dev;
        }

        // biased: divided by d, not d - 1
        // Biased: divided by d, not d - 1. The unbiased estimator gives
        // -0.042610552 where pytorch gives -0.042635925, which misses the
        // 1e-4 tolerance.
        const vari = sum / dn;

        const inv: f32 = @floatCast(1 / @sqrt(vari + eps));

        const base = i * d;
        for (0..d) |c| {
            dst[base + c] = (r.data[c] - mu) * inv * gamma.data[c] + beta.data[c];
        }
    }

    return Tensor.init(dst, &.{ T, d });
}

pub fn gelu(x: Tensor, dst: []f32) TensorError!Tensor {
    if (!x.isContiguous()) return TensorError.NotContiguous;
    if (dst.len != x.numel()) return TensorError.ShapeMismatch;

    const sqrt_two_by_pi: f32 = @sqrt(2.0 / std.math.pi);
    for (x.data, 0..) |v, i| {
        const inner_term = v + 0.044715 * v * v * v;
        const temp = sqrt_two_by_pi * inner_term;
        const tanh = std.math.tanh(temp);
        const res = 0.5 * v * (1 + tanh);
        dst[i] = res;
    }

    return Tensor.init(dst, x.shape[0..x.rank]);
}

pub fn addInto(src: Tensor, acc: []f32) TensorError!Tensor {
    if (!src.isContiguous()) return TensorError.NotContiguous;
    if (acc.len != src.numel()) return TensorError.ShapeMismatch;
    for (acc, src.data) |*a, v| a.* += v;
    return Tensor.init(acc, src.shape[0..src.rank]);
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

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
    // The guards run in order: rank, inner dimensions, contiguity, dst length.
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

    // a transposed operand is a view with non-natural strides. the inner
    // dimensions have to agree first, so tr is (3,2) and the right operand (2,2).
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
    const x = try embed(wte, wpe, &ids, &dst);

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
    _ = try embed(wte, wpe, &same_twice, &dst);
    // wte[1]=2, so 2+10 and 2+20
    try std.testing.expectEqualSlices(f32, &.{ 12, 22 }, &dst);
}

test "embed: guards, including the two row() gives for free" {
    var wte_buf = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var wpe_buf = [_]f32{ 100, 200, 300, 1000, 2000, 3000 };
    const wte = try Tensor.init(&wte_buf, &.{ 4, 3 });
    const wpe = try Tensor.init(&wpe_buf, &.{ 2, 3 });
    var dst: [6]f32 = undefined;
    const ids = [_]u64{ 2, 0 };

    var too_small: [3]f32 = undefined;
    try std.testing.expectError(TensorError.ShapeMismatch, embed(wte, wpe, &ids, &too_small));

    const v = try Tensor.init(&wte_buf, &.{12});
    try std.testing.expectError(TensorError.NotAMatrix, embed(v, wpe, &ids, &dst));

    // a token id past the end of the vocabulary. row() rejects it, so embed
    // never has to check the vocabulary size itself.
    const bad_id = [_]u64{ 99, 0 };
    try std.testing.expectError(TensorError.IndexOutOfRange, embed(wte, wpe, &bad_id, &dst));

    // more positions than wpe has rows. on the real model wpe has 1024 rows,
    // so this same guard is what enforces GPT-2's context limit.
    const too_long = [_]u64{ 0, 1, 2 };
    var nine: [9]f32 = undefined;
    try std.testing.expectError(TensorError.IndexOutOfRange, embed(wte, wpe, &too_long, &nine));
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

    const x3 = try Tensor.init(&xbuf, &.{ 1, 2, 3 });
    try std.testing.expectError(TensorError.NotAMatrix, layernorm(x3, g, b, 1e-5, &dst));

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

test "gelu: the stage 12 to 13 transition, bit exact" {
    // Straight out of ref/trace_output.txt: the first four values of c_fc's
    // output going in, the first four of stage 13 coming out. No tolerance,
    // because gelu is elementwise and f32 has one right answer per input.
    var xbuf = [_]f32{ 0.103917, -2.684440, -3.143158, -2.129766 };
    var dst: [4]f32 = undefined;

    const x = try Tensor.init(&xbuf, &.{4});
    const y = try gelu(x, &dst);

    try std.testing.expectEqual([4]u64{ 4, 1, 1, 1 }, y.shape);
    try std.testing.expectEqualSlices(f32, &.{
        0.0562587976,
        -0.00927837472,
        -0.00227223593,
        -0.0351351015,
    }, &dst);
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

    try std.testing.expectApproxEqAbs(@as(f32, -0.00891476497), dst[0], 1e-9);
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
    // positive passes through, a large negative vanishes.
    var edge = [_]f32{ 0, 12, -12 };
    var dst: [3]f32 = undefined;
    const e = try Tensor.init(&edge, &.{3});
    _ = try gelu(e, &dst);
    try std.testing.expectEqual(@as(f32, 0), dst[0]);
    try std.testing.expectEqual(@as(f32, 12), dst[1]);
    try std.testing.expectEqual(@as(f32, 0), dst[2]); // -0.0, and -0.0 == 0.0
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
