const std = @import("std");
const Io = std.Io;
const tensors = @import("tensors.zig");
const Tensor = tensors.Tensor;
const TensorError = tensors.TensorError;
const ops = @import("ops.zig");

pub const Sampler = struct {
    rng: std.Random.DefaultPrng,
    probs: []f32, //vocab size
    temperature: f32,

    pub fn init(gpa: std.mem.Allocator, vocab_size: usize, seed: u64, temp: f32) !Sampler {
        const probs_buf = try gpa.alloc(f32, vocab_size);

        const rng = std.Random.DefaultPrng.init(seed);
        return Sampler{
            .rng = rng,
            .probs = probs_buf,
            .temperature = temp,
        };
    }

    pub fn deinit(self: *Sampler, gpa: std.mem.Allocator) void {
        gpa.free(self.probs);
    }

    pub fn sample(self: *Sampler, logits: Tensor) !u64 {
        if (logits.rank != 1) return TensorError.NotAVector;
        if (self.probs.len != logits.shape[0]) return TensorError.ShapeMismatch;

        if (self.temperature == 0) return try ops.argmax(logits);

        const N = self.probs.len;

        const inv = 1 / self.temperature;
        for (0..N) |i| {
            self.probs[i] = logits.data[i] * inv;
        }

        const scaled = try Tensor.init(self.probs, &.{N});

        _ = try ops.softmax(scaled, self.probs);

        const dart = self.rng.random().float(f32);
        var cdf: f32 = 0;
        for (self.probs, 0..) |prob, i| {
            cdf += prob;
            if (dart < cdf) return i;
        }

        return self.probs.len - 1;
    }
};

// -------------------------------------------------------------------------
// tests
// -------------------------------------------------------------------------
//
// three ways to test a function that answers differently every call:
//
//   degenerate   build a distribution with one possible answer, then the
//                randomness cannot show. a deterministic test of a random thing
//   fixed seed   same seed, same sequence. pins behaviour, catches regressions
//   statistical  draw many times and check the counts match the probabilities.
//                the only one that tests the distribution rather than a path

const testing = std.testing;

fn rowOf(buf: []f32) !Tensor {
    return Tensor.init(buf, &.{buf.len});
}

test "sample: temperature 0 is argmax, and it never varies" {
    var smp = try Sampler.init(testing.allocator, 4, 42, 0.0);
    defer smp.deinit(testing.allocator);

    var logits = [_]f32{ -3.5, 0.25, 9.0, 0.5 };
    const row = try rowOf(&logits);
    for (0..8) |_| try testing.expectEqual(@as(u64, 2), try smp.sample(row));
}

test "sample: a token holding all the mass is always the one picked" {
    // degenerate: softmax of this is about {0, 1, 0, 0}, so there is only one
    // answer the dart can give, whatever the coin says
    var smp = try Sampler.init(testing.allocator, 4, 7, 1.0);
    defer smp.deinit(testing.allocator);

    var logits = [_]f32{ -100, 0, -100, -100 };
    const row = try rowOf(&logits);
    for (0..200) |_| try testing.expectEqual(@as(u64, 1), try smp.sample(row));
}

test "sample: the dart lands in proportion to the probabilities" {
    // statistical. equal logits means 25% each, so a cdf walk that is off by
    // one slot, or compares the wrong way round, skews the counts immediately
    var smp = try Sampler.init(testing.allocator, 4, 1234, 1.0);
    defer smp.deinit(testing.allocator);

    var logits = [_]f32{ 0, 0, 0, 0 };
    const row = try rowOf(&logits);

    var hits = [_]u32{ 0, 0, 0, 0 };
    const draws = 40_000;
    for (0..draws) |_| hits[try smp.sample(row)] += 1;

    for (hits) |h| {
        const share = @as(f64, @floatFromInt(h)) / draws;
        try testing.expect(share > 0.235 and share < 0.265);
    }
}

test "sample: an uneven distribution comes out uneven, in the right order" {
    // softmax{2,1,0} is about {0.665, 0.245, 0.090}. the shape of the answer
    // has to survive the walk, not just the total
    var smp = try Sampler.init(testing.allocator, 3, 99, 1.0);
    defer smp.deinit(testing.allocator);

    var logits = [_]f32{ 2, 1, 0 };
    const row = try rowOf(&logits);

    var hits = [_]u32{ 0, 0, 0 };
    for (0..40_000) |_| hits[try smp.sample(row)] += 1;

    try testing.expect(hits[0] > hits[1] and hits[1] > hits[2]);
    const p0 = @as(f64, @floatFromInt(hits[0])) / 40_000;
    try testing.expect(p0 > 0.645 and p0 < 0.685);
}

test "sample: the same seed replays, a different seed does not" {
    // the reason a seed is printed next to the output: a run you cannot
    // reproduce is a bug you cannot chase
    var logits = [_]f32{ 1, 2, 3, 4, 5 };
    const row = try rowOf(&logits);

    var first: [12]u64 = undefined;
    var a = try Sampler.init(testing.allocator, 5, 42, 1.0);
    defer a.deinit(testing.allocator);
    for (&first) |*slot| slot.* = try a.sample(row);

    var b = try Sampler.init(testing.allocator, 5, 42, 1.0);
    defer b.deinit(testing.allocator);
    for (first) |want| try testing.expectEqual(want, try b.sample(row));

    // and a different seed has to diverge somewhere in twelve draws
    var c = try Sampler.init(testing.allocator, 5, 43, 1.0);
    defer c.deinit(testing.allocator);
    var same = true;
    for (first) |want| {
        if (try c.sample(row) != want) same = false;
    }
    try testing.expect(!same);
}

test "sample: the rng advances, so one sampler does not repeat itself" {
    // a value receiver instead of *Sampler would copy the state, advance the
    // copy and throw it away. this is the test that would catch that
    var smp = try Sampler.init(testing.allocator, 5, 5, 1.0);
    defer smp.deinit(testing.allocator);

    var logits = [_]f32{ 0, 0, 0, 0, 0 };
    const row = try rowOf(&logits);

    var seen = [_]bool{ false, false, false, false, false };
    for (0..60) |_| seen[try smp.sample(row)] = true;
    for (seen) |s| try testing.expect(s);
}

test "sample: low temperature sharpens, high temperature flattens" {
    // the property temperature actually has. same logits, same seed, and only
    // the divisor differs. a sampler that ignores temperature fails this
    var logits = [_]f32{ 3, 2, 1, 0 };
    const row = try rowOf(&logits);

    var cold = try Sampler.init(testing.allocator, 4, 2024, 0.25);
    defer cold.deinit(testing.allocator);
    var hot = try Sampler.init(testing.allocator, 4, 2024, 4.0);
    defer hot.deinit(testing.allocator);

    var cold_top: u32 = 0;
    var hot_top: u32 = 0;
    for (0..20_000) |_| {
        if (try cold.sample(row) == 0) cold_top += 1;
        if (try hot.sample(row) == 0) hot_top += 1;
    }

    // cold is nearly greedy, hot is nearly uniform over four slots
    try testing.expect(cold_top > 19_000);
    try testing.expect(hot_top > 4_500 and hot_top < 7_000);
}

test "sample: guards" {
    var smp = try Sampler.init(testing.allocator, 4, 1, 1.0);
    defer smp.deinit(testing.allocator);

    var four = [_]f32{ 1, 2, 3, 4 };
    const matrix = try Tensor.init(&four, &.{ 2, 2 });
    try testing.expectError(TensorError.NotAVector, smp.sample(matrix));

    // a sampler built for a 4 token vocabulary must refuse a row of 3
    var three = [_]f32{ 1, 2, 3 };
    const wrong = try rowOf(&three);
    try testing.expectError(TensorError.ShapeMismatch, smp.sample(wrong));
}

test "init: the scratch is the vocabulary size, and deinit frees it" {
    // std.testing.allocator fails the test on a leak, so deinit is checked
    // by this test existing at all
    var smp = try Sampler.init(testing.allocator, 50257, 0, 1.0);
    defer smp.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 50257), smp.probs.len);
    try testing.expectEqual(@as(f32, 1.0), smp.temperature);
}
