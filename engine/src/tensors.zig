//! a flat run of floats read as a shaped array. a tensor is a view: it owns
//! nothing and allocates nothing.

const std = @import("std");
const Io = std.Io;

pub const TensorError = error{
    TooManyDimensions,
    ZeroDimensions, // rank 0, not a zero length dimension
    ZeroLengthDimension, // a dimension of 0, so the row divisions would trap
    ShapeMismatch, // buffer length disagrees with the shape product
    Overflow, // std.math.mul on the shape product; zig error tags are global
    NotAMatrix,
    NotAVector,
    RowNotContiguous, // last stride is not 1, so a row is not a slice
    NotContiguous, // strides do not match the shape, cannot walk flat
    InnerDimensionMismatch, // A(M,K) @ B(K,N) needs A's K to equal B's K
    IndexOutOfRange,
};

pub const Tensor = struct {
    data: []align(1) const f32, // borrows, points into the mmap, read only
    shape: [4]u64, // elements along each dimension
    strides: [4]u64, // elements to step to move one along a dimension
    rank: u8, // how many slots are real; the rest are shape 1

    // seed the last stride at 1, fill leftwards
    pub fn init(data: []align(1) const f32, shape: []const u64) TensorError!Tensor {
        if (shape.len > 4) return TensorError.TooManyDimensions;
        if (shape.len == 0) return TensorError.ZeroDimensions;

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

        if (data.len != n) return TensorError.ShapeMismatch;
        return Tensor{
            .data = data,
            .shape = dims,
            .strides = strides,
            .rank = @intCast(rank),
        };
    }

    // through the strides, so it is right on a transposed view
    pub fn at(self: Tensor, idx: anytype) f32 {
        var off: u64 = 0;
        comptime std.debug.assert(idx.len <= 4);
        inline for (idx, 0..) |i, j| {
            off += @as(u64, i) * self.strides[j];
        }

        return self.data[off];
    }

    // same arithmetic as at(), but the address. read only
    pub fn ptr(self: Tensor, idx: anytype) *align(1) const f32 {
        var off: u64 = 0;
        comptime std.debug.assert(idx.len <= 4);
        inline for (idx, 0..) |i, j| {
            off += @as(u64, i) * self.strides[j];
        }

        return &self.data[off];
    }

    // strides match the shape, so data can be walked flat
    pub fn isContiguous(self: Tensor) bool {
        var strides: [4]u64 = @splat(0);

        var i: usize = self.rank;
        strides[self.rank - 1] = 1;

        while (i > 0) {
            i -= 1;
            if (i > 0) strides[i - 1] = strides[i] * self.shape[i];
        }

        return std.mem.eql(u64, strides[0..self.rank], self.strides[0..self.rank]);
    }

    // absent dimensions are 1, so no rank check
    pub fn numel(self: Tensor) u64 {
        return self.shape[0] * self.shape[1] * self.shape[2] * self.shape[3];
    }

    // view -> dense, in view order. caller allocates: align 4 in, align 1 out, panics
    pub fn toContiguous(self: Tensor, dst: []f32) TensorError!Tensor {
        if (dst.len != self.numel()) return TensorError.ShapeMismatch;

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

    // swaps the dims and their strides. free; operating on the result is not
    pub fn transpose(self: Tensor) TensorError!Tensor {
        if (self.rank != 2) return TensorError.NotAMatrix;
        var result = self;
        std.mem.swap(u64, &result.shape[0], &result.shape[1]);
        std.mem.swap(u64, &result.strides[0], &result.strides[1]);
        return result;
    }

    // row i as a rank 1 view over the same bytes. matrices only
    pub fn row(self: Tensor, i: u64) TensorError!Tensor {
        if (self.rank != 2) return TensorError.NotAMatrix;
        if (self.strides[1] != 1) return TensorError.RowNotContiguous;
        if (i >= self.shape[0]) return TensorError.IndexOutOfRange;
        const data = self.data[i * self.strides[0] ..][0..self.shape[1]];
        return try Tensor.init(data, &.{self.shape[1]});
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
fn aligned(s: []align(1) const f32) []const f32 {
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

test "at and ptr: reach one element through the strides" {
    // `at` and `ptr` take an `anytype` tuple, which makes them GENERIC. A generic
    // body is only type-checked when something calls it with concrete types, so
    // `_ = &Tensor.at` checks nothing and `zig build` stays green on a broken
    // body. These calls are the only thing that compiles them at all.
    var buf: [12]f32 = undefined;
    for (&buf, 0..) |*v, i| v.* = @floatFromInt(i);
    const t = try Tensor.init(&buf, &.{ 3, 4 });

    // flat = i*strides[0] + j*strides[1], strides are (4,1)
    try std.testing.expectEqual(@as(f32, 9), t.at(.{ 2, 1 })); // 2*4 + 1*1
    try std.testing.expectEqual(@as(f32, 3), t.at(.{ 0, 3 })); // 0*4 + 3*1
    try std.testing.expectEqual(@as(f32, 11), t.at(.{ 2, 3 })); // 2*4 + 3*1
    try std.testing.expectEqual(@as(f32, 0), t.at(.{ 0, 0 }));

    // ptr does the same arithmetic as at but hands back the address, so it
    // has to land on the exact element in the caller's own buffer.
    try std.testing.expectEqual(&buf[5], t.ptr(.{ 1, 1 })); // 1*4 + 1*1
    try std.testing.expectEqual(&buf[0], t.ptr(.{ 0, 0 }));
    try std.testing.expectEqual(&buf[11], t.ptr(.{ 2, 3 }));
    try std.testing.expectEqual(@as(f32, 5), t.ptr(.{ 1, 1 }).*);
}

test "at: works at every rank" {
    var buf: [12]f32 = undefined;
    for (&buf, 0..) |*v, i| v.* = @floatFromInt(i);

    const v = try Tensor.init(&buf, &.{12});
    try std.testing.expectEqual(@as(f32, 7), v.at(.{7}));

    const c = try Tensor.init(&buf, &.{ 2, 3, 2 }); // strides (6,2,1)
    try std.testing.expectEqual(@as(f32, 0), c.at(.{ 0, 0, 0 }));
    try std.testing.expectEqual(@as(f32, 11), c.at(.{ 1, 2, 1 })); // 6 + 4 + 1
}

test "isContiguous: true when the strides match the shape" {
    var buf: [12]f32 = undefined;

    try std.testing.expect((try Tensor.init(&buf, &.{ 3, 4 })).isContiguous());
    try std.testing.expect((try Tensor.init(&buf, &.{12})).isContiguous());
    try std.testing.expect((try Tensor.init(&buf, &.{ 2, 1, 2, 3 })).isContiguous());

    // a hand-made transposed view: the strides no longer match the shape
    var tr = try Tensor.init(&buf, &.{ 3, 4 });
    tr.shape[0] = 4;
    tr.shape[1] = 3;
    tr.strides[0] = 1;
    tr.strides[1] = 4;
    try std.testing.expect(!tr.isContiguous());
}

test "transpose: a view over the same bytes, nothing copied" {
    var buf: [12]f32 = undefined;
    for (&buf, 0..) |*v, i| v.* = @floatFromInt(i);
    const t = try Tensor.init(&buf, &.{ 3, 4 });

    const tr = try t.transpose();
    try std.testing.expectEqual([4]u64{ 4, 3, 1, 1 }, tr.shape);
    try std.testing.expectEqual([4]u64{ 1, 4, 0, 0 }, tr.strides);
    // the strides assertion above is the one that matters: swapping shape but
    // not strides, or swapping the wrong pair, still produces a plausible shape.
    try std.testing.expectEqual(t.data.ptr, tr.data.ptr);
    try std.testing.expect(!tr.isContiguous());

    // every element agrees with the original, indices flipped
    for (0..3) |i| for (0..4) |j| {
        try std.testing.expectEqual(t.at(.{ i, j }), tr.at(.{ j, i }));
    };

    // transposing twice is the identity
    const back = try tr.transpose();
    try std.testing.expectEqual(t.shape, back.shape);
    try std.testing.expectEqual(t.strides, back.strides);
    try std.testing.expect(back.isContiguous());

    // and the original was never mutated: `self` arrives by value
    try std.testing.expectEqual([4]u64{ 3, 4, 1, 1 }, t.shape);
    try std.testing.expectEqual([4]u64{ 4, 1, 0, 0 }, t.strides);
}

test "transpose: only matrices" {
    var buf: [12]f32 = undefined;
    try std.testing.expectError(error.NotAMatrix, (try Tensor.init(&buf, &.{12})).transpose());
    try std.testing.expectError(error.NotAMatrix, (try Tensor.init(&buf, &.{ 2, 3, 2 })).transpose());
}

test "transpose then toContiguous: the view and the copy agree everywhere" {
    // the two functions together: a free transpose, then materialised once.
    const gpa = std.testing.allocator;
    var buf: [12]f32 = undefined;
    for (&buf, 0..) |*v, i| v.* = @floatFromInt(i);

    const tr = try (try Tensor.init(&buf, &.{ 3, 4 })).transpose();
    const dst = try gpa.alloc(f32, tr.numel());
    defer gpa.free(dst);
    const dense = try tr.toContiguous(dst);

    try std.testing.expect(!tr.isContiguous());
    try std.testing.expect(dense.isContiguous());
    try std.testing.expectEqual(tr.shape, dense.shape);

    // materialising must not change what any index returns
    for (0..4) |i| for (0..3) |j| {
        try std.testing.expectEqual(tr.at(.{ i, j }), dense.at(.{ i, j }));
    };
}
