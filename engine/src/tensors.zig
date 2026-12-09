const std = @import("std");
const Io = std.Io;

pub const Tensor = struct {
    data: []align(1) f32, //borrows, and points into mmap
    shape: [4]u64,
    strides: [4]u64,
    rank: u8,

    pub fn init(data: []align(1) f32, shape: []const u64) !Tensor {
        if (shape.len > 4) return error.TooManyDimensions;
        if (shape.len == 0) return error.ZeroDimensions;

        const rank = shape.len;
        var n: u64 = 1;
        var strides: [4]u64 = @splat(0);
        var dims: [4]u64 = @splat(1);
        strides[rank - 1] = 1;
        var i: usize = rank;
        while (i > 0) {
            i -= 1;
            n = try std.math.mul(u64, n, shape[i]);
            if (i > 0) strides[i - 1] = strides[i] * shape[i];
        }

        @memcpy(dims[0..rank], shape);

        if (data.len != n) return error.ShapeMismatch;
        return Tensor{
            .data = data,
            .shape = dims,
            .strides = strides,
            .rank = @intCast(rank),
        };
    }

    pub fn numel(self: Tensor) u64 {
        return self.shape[0] * self.shape[1] * self.shape[2] * self.shape[3];
    }

    pub fn toContiguous(self: Tensor, dst: []f32) !Tensor {
        if (dst.len != self.numel()) return error.ShapeMismatch;

        var dest: usize = 0;
        for (0..self.shape[0]) |a0| {
            for (0..self.shape[1]) |a1| {
                for (0..self.shape[2]) |a2| {
                    for (0..self.shape[3]) |a3| {
                        const src = a0 * self.strides[0] + a1 * self.strides[1] + a2 * self.strides[2] + a3 * self.strides[3];
                        dst[dest] = self.data[src];
                        dest += 1;
                    }
                }
            }
        }

        return try Tensor.init(dst, self.shape[0..self.rank]);
    }
};

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

/// `Tensor.data` is `[]align(1) f32` because a tensor may point into a memory
/// mapping whose f32s are not on 4-byte boundaries. `expectEqualSlices` wants a
/// normally aligned slice, so a comparison has to assert the alignment back.
/// That is only honest for memory the test itself owns: a buffer from an
/// allocator or a stack array really is aligned. The same cast over archive
/// data would be a lie, and ReleaseSafe would catch it.
fn aligned(s: []align(1) f32) []const f32 {
    return @alignCast(s);
}

test "init: row-major strides, every rank" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { shape: []const u64, strides: [4]u64, n: u64 }{
        .{ .shape = &.{ 3, 4 }, .strides = .{ 4, 1, 0, 0 }, .n = 12 },
        .{ .shape = &.{ 2, 3, 4 }, .strides = .{ 12, 4, 1, 0 }, .n = 24 },
        .{ .shape = &.{ 768, 2304 }, .strides = .{ 2304, 1, 0, 0 }, .n = 1769472 },
        .{ .shape = &.{768}, .strides = .{ 1, 0, 0, 0 }, .n = 768 },
    };
    for (cases) |c| {
        const buf = try gpa.alloc(f32, c.n);
        defer gpa.free(buf);
        const t = try Tensor.init(buf, c.shape);
        try std.testing.expectEqual(c.strides, t.strides);
        try std.testing.expectEqual(@as(u8, @intCast(c.shape.len)), t.rank);
        try std.testing.expectEqual(c.n, t.numel());
    }
}

test "init: absent dimensions are 1, so numel needs no rank" {
    // This is what lets numel be one multiply and toContiguous be four
    // unconditional loops. If these were 0, both would break.
    var buf: [768]f32 = @splat(0);
    const t = try Tensor.init(&buf, &.{768});
    try std.testing.expectEqual([4]u64{ 768, 1, 1, 1 }, t.shape);
    try std.testing.expectEqual(@as(u64, 768), t.numel());
}

test "init: rejects bad shapes" {
    var buf: [12]f32 = @splat(0);
    try std.testing.expectError(error.TooManyDimensions, Tensor.init(&buf, &.{ 1, 1, 1, 1, 1 }));
    try std.testing.expectError(error.ZeroDimensions, Tensor.init(&buf, &.{}));
    try std.testing.expectError(error.ShapeMismatch, Tensor.init(&buf, &.{ 3, 5 }));
    // shape comes from a file in practice, so the product is checked for overflow
    try std.testing.expectError(error.Overflow, Tensor.init(&buf, &.{ 18446744073709551615, 2 }));
}

test "toContiguous: a transposed view materialises in view order" {
    const gpa = std.testing.allocator;
    var buf: [12]f32 = undefined;
    for (&buf, 0..) |*v, i| v.* = @floatFromInt(i);

    // (3,4) over 0..11, then transposed by hand: swap shape, swap strides.
    var tr = try Tensor.init(&buf, &.{ 3, 4 });
    tr.shape[0] = 4;
    tr.shape[1] = 3;
    tr.strides[0] = 1;
    tr.strides[1] = 4;

    const dst = try gpa.alloc(f32, tr.numel());
    defer gpa.free(dst);
    const c = try tr.toContiguous(dst);

    // reading the view in logical order gives 0,4,8,1,5,9,... so that is
    // exactly what the dense copy must hold.
    try std.testing.expectEqualSlices(
        f32,
        &.{ 0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11 },
        aligned(c.data),
    );
    // and the copy carries natural strides for its own shape
    try std.testing.expectEqual([4]u64{ 4, 3, 1, 1 }, c.shape);
    try std.testing.expectEqual([4]u64{ 3, 1, 0, 0 }, c.strides);
}

test "toContiguous: already dense data survives unchanged" {
    const gpa = std.testing.allocator;
    var buf: [12]f32 = undefined;
    for (&buf, 0..) |*v, i| v.* = @floatFromInt(i);

    const t = try Tensor.init(&buf, &.{ 3, 4 });
    const dst = try gpa.alloc(f32, t.numel());
    defer gpa.free(dst);
    const c = try t.toContiguous(dst);

    try std.testing.expectEqualSlices(f32, aligned(t.data), aligned(c.data));
    try std.testing.expectEqual(t.shape, c.shape);
    try std.testing.expectEqual(t.strides, c.strides);
    // it is a COPY, not the same memory
    try std.testing.expect(t.data.ptr != c.data.ptr);
}

test "toContiguous: rank 4 with a degenerate dimension" {
    const gpa = std.testing.allocator;
    var buf: [12]f32 = undefined;
    for (&buf, 0..) |*v, i| v.* = @floatFromInt(i);

    // (2,1,2,3): the size-1 dimension must contribute a factor of 1, not skip
    const t = try Tensor.init(&buf, &.{ 2, 1, 2, 3 });
    try std.testing.expectEqual(@as(u64, 12), t.numel());
    try std.testing.expectEqual([4]u64{ 6, 6, 3, 1 }, t.strides);

    const dst = try gpa.alloc(f32, t.numel());
    defer gpa.free(dst);
    const c = try t.toContiguous(dst);
    try std.testing.expectEqualSlices(f32, aligned(t.data), aligned(c.data));
}
