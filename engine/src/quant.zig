//! q8_0: 32 weights share one f16 scale, so 34 bytes carry what 128 did.
//! the scale is the group's largest magnitude over 127, which puts the
//! loudest weight of every group exactly on 127 and bounds the rest at d/2.

const std = @import("std");

pub const QuantError = error{
    NotGrouped, // src.len is not a multiple of 32, so the last group is short
    QuantLenMismatch, // one i8 a weight, so q is src.len long
    ScalesLenMismatch, // one f16 a group, so scales is src.len / 32 long
};

pub fn quantizeQ8(src: []align(1) const f32, q: []i8, scales: []align(1) f16) QuantError!void {
    if (src.len % 32 != 0) return QuantError.NotGrouped;
    if (q.len != src.len) return QuantError.QuantLenMismatch;
    if (scales.len != src.len / 32) return QuantError.ScalesLenMismatch;

    for (0..src.len / 32) |group| {
        const gp: *align(1) const [32]f32 = src[group * 32 ..][0..32];
        var abmax: f32 = 0;
        for (gp) |weight| abmax = @max(abmax, @abs(weight));
        const one_two_seven: f32 = @floatFromInt(127);
        const d = abmax / one_two_seven;
        const df16: f16 = @floatCast(d);
        // multiply and dont divide
        const id = if (d != 0) 1 / d else 0;
        scales[group] = df16;
        const quant = q[group * 32 ..][0..32];
        for (0..quant.len) |i| {
            const val = gp[i] * id;
            // i8 range
            const clamped = std.math.clamp(val, -127, 127);
            const n: i8 = @intFromFloat(@round(clamped));
            quant[i] = n;
        }
    }
}

// q and scales are windows into the model's one slab, never owned here
pub const Tensor = struct { q: []i8, scales: []align(1) f16, shape: [4]u64 };

// two groups, because a single group passes even when every group writes into
// the first 32 slots. group 0 carries an outlier, group 1 is quiet, so the
// same slice tests both the blocking and the error it was meant to avoid
fn fixture(src: *[64]f32) void {
    for (0..32) |i| src[i] = (@as(f32, @floatFromInt(i)) - 16) * 0.005;
    src[7] = 4.5; // the outlier the whole group now pays for
    for (0..32) |i| src[32 + i] = (@as(f32, @floatFromInt(i)) - 16) * 0.0005;
}

test "quantizeQ8: every weight lands inside half a step of its own scale" {
    var src: [64]f32 = undefined;
    fixture(&src);
    var q: [64]i8 = undefined;
    var scales: [2]f16 = undefined;
    try quantizeQ8(&src, &q, &scales);

    for (0..2) |g| {
        const d16: f32 = @floatCast(scales[g]);
        try std.testing.expect(d16 > 0);

        // the quantizer rounds on the f32 grid and we reconstruct on the f16
        // one, so the bound is half a step plus the shift between the two
        var amax: f32 = 0;
        for (src[g * 32 ..][0..32]) |w| amax = @max(amax, @abs(w));
        const d32 = amax / 127;
        const limit = d32 / 2 + 127 * @abs(d16 - d32);

        for (0..32) |i| {
            const k = g * 32 + i;
            const back = @as(f32, @floatFromInt(q[k])) * d16;
            try std.testing.expect(@abs(back - src[k]) <= limit);
        }
    }
}

test "quantizeQ8: the loudest weight of each group lands on 127" {
    var src: [64]f32 = undefined;
    fixture(&src);
    var q: [64]i8 = undefined;
    var scales: [2]f16 = undefined;
    try quantizeQ8(&src, &q, &scales);

    try std.testing.expectEqual(@as(i8, 127), q[7]); // +4.5, group 0
    try std.testing.expectEqual(@as(i8, -127), q[32]); // -0.008, group 1, so
    // group 1 was really written and not folded onto group 0

    // the quiet weights of group 0 are crushed by the outlier's scale
    const d0: f32 = @floatCast(scales[0]);
    try std.testing.expect(d0 > 0.03); // 4.5 / 127
    try std.testing.expect(@abs(q[0]) <= 3); // 0.08 is 2 ticks of 0.0354
}

test "quantizeQ8: an all zero group stays zero and does not divide by it" {
    var src: [32]f32 = @splat(0);
    var q: [32]i8 = undefined;
    var scales: [1]f16 = undefined;
    try quantizeQ8(&src, &q, &scales);

    try std.testing.expectEqual(@as(f16, 0), scales[0]);
    for (q) |n| try std.testing.expectEqual(@as(i8, 0), n);
}

test "quantizeQ8: each length mismatch has its own error" {
    var big: [33]f32 = @splat(0);
    var qbig: [33]i8 = undefined;
    var s1: [1]f16 = undefined;
    try std.testing.expectError(QuantError.NotGrouped, quantizeQ8(&big, &qbig, &s1));

    var src: [32]f32 = @splat(0);
    var qshort: [31]i8 = undefined;
    try std.testing.expectError(QuantError.QuantLenMismatch, quantizeQ8(&src, &qshort, &s1));

    var q: [32]i8 = undefined;
    var s2: [2]f16 = undefined;
    try std.testing.expectError(QuantError.ScalesLenMismatch, quantizeQ8(&src, &q, &s2));
}
