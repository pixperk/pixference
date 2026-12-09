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
    var abuf = [_]f32{ 1, 2, 3, 4, 5, 6 };          // (2,3)
    var bbuf = [_]f32{ 7, 8, 9, 10, 11, 12 };       // (2,3), want its transpose

    const a = try Tensor.init(&abuf, &.{ 2, 3 });
    const bt = try (try Tensor.init(&bbuf, &.{ 2, 3 })).transpose();  // (3,2) view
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
            .m = 2,  .k = 3,   .n = 2,
            .spots = &.{ .{ 0, 4 }, .{ 1, 3 }, .{ 2, 4 }, .{ 3, -3 } },
            .sum = 8, .abs_sum = 14,
        },
        .{
            .name = "tall",
            .m = 64, .k = 768, .n = 8,
            .spots = &.{ .{ 0, -4 }, .{ 1, 1 }, .{ 8, 0 }, .{ 256, -2 }, .{ 511, -4 } },
            .sum = -7, .abs_sum = 1501,
        },
        .{
            .name = "gpt2 qkv, 16 tokens",
            .m = 16, .k = 768, .n = 2304,
            .spots = &.{ .{ 0, 3 }, .{ 1, -2 }, .{ 2304, 1 }, .{ 18432, 1 }, .{ 36863, -2 } },
            .sum = -10, .abs_sum = 112414,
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
