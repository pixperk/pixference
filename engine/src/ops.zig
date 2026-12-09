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
