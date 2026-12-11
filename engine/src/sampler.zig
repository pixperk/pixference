const std = @import("std");
const tensors = @import("tensors.zig");
const Tensor = tensors.Tensor;
const TensorError = tensors.TensorError;
const ops = @import("ops.zig");

// logits -> /tau -> softmax -> crop -> sort -> top-k -> top-p -> dart.
// the rng has to survive between calls, so this is a struct and not an op
pub const Sampler = struct {
    rng: std.Random.DefaultPrng,
    probs: []f32, // vocab size
    temperature: f32,
    top_k: usize, // 0 = off
    top_p: f32, // >= 1 = off
    probindex: []ProbIndex,

    // owns two vocab-sized buffers. temp 0 is greedy, top_k 0 and top_p 1 are off
    pub fn init(gpa: std.mem.Allocator, vocab_size: usize, seed: u64, temp: f32, top_k: usize, top_p: f32) !Sampler {
        const probs_buf = try gpa.alloc(f32, vocab_size);
        const probindex_buf = try gpa.alloc(ProbIndex, vocab_size);

        const rng = std.Random.DefaultPrng.init(seed);
        return Sampler{ .rng = rng, .probs = probs_buf, .temperature = temp, .top_k = top_k, .top_p = top_p, .probindex = probindex_buf };
    }

    // the allocator comes back in, the struct never stores one
    pub fn deinit(self: *Sampler, gpa: std.mem.Allocator) void {
        gpa.free(self.probindex);
        gpa.free(self.probs);
    }

    // one row of logits in, one token id out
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

        // values smaller than (1 - top_p) / (n - 1) cannot be part of the result,
        // so crop them out as candidates before sorting
        const n_minus_1: f32 = @floatFromInt(N - 1);
        const cutoff: f32 = (1 - self.top_p) / n_minus_1;

        var n0: u64 = 0;
        for (0..N) |i| {
            if (self.probs[i] >= cutoff) {
                self.probindex[n0] = .{ .prob = self.probs[i], .index = @intCast(i) };
                n0 += 1;
            }
        }
        // [0..n0] only. past n0 is the last call's leftovers
        if (self.top_k != 0 or self.top_p < 1) std.mem.sortUnstable(ProbIndex, self.probindex[0..n0], {}, biggerProbFirst);
        if (self.top_k > 0 and self.top_k < n0) n0 = self.top_k;
        var cum: f32 = 0;
        for (self.probindex[0..n0], 0..) |prob, i| {
            cum += prob.prob;
            if (cum > self.top_p) {
                n0 = i + 1;
                break;
            }
        }

        // the survivors sum to cum, so scale the dart instead of renormalising
        const dart = (self.rng.random().float(f32)) * cum;
        var cdf: f32 = 0;
        for (self.probindex[0..n0]) |prob| {
            cdf += prob.prob;
            if (dart < cdf) return prob.index;
        }

        return self.probindex[n0 - 1].index; // in case of rounding errors
    }
};

// the index has to travel with the probability: sorting moves everything
const ProbIndex = struct {
    prob: f32,
    index: u32,
};

// descending, so > and not <
fn biggerProbFirst(_: void, a: ProbIndex, b: ProbIndex) bool {
    return a.prob > b.prob;
}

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
    var smp = try Sampler.init(testing.allocator, 4, 42, 0.0, 0, 1.0);
    defer smp.deinit(testing.allocator);

    var logits = [_]f32{ -3.5, 0.25, 9.0, 0.5 };
    const row = try rowOf(&logits);
    for (0..8) |_| try testing.expectEqual(@as(u64, 2), try smp.sample(row));
}

test "sample: a token holding all the mass is always the one picked" {
    // degenerate: softmax of this is about {0, 1, 0, 0}, so there is only one
    // answer the dart can give, whatever the coin says
    var smp = try Sampler.init(testing.allocator, 4, 7, 1.0, 0, 1.0);
    defer smp.deinit(testing.allocator);

    var logits = [_]f32{ -100, 0, -100, -100 };
    const row = try rowOf(&logits);
    for (0..200) |_| try testing.expectEqual(@as(u64, 1), try smp.sample(row));
}

test "sample: the dart lands in proportion to the probabilities" {
    // statistical. equal logits means 25% each, so a cdf walk that is off by
    // one slot, or compares the wrong way round, skews the counts immediately
    var smp = try Sampler.init(testing.allocator, 4, 1234, 1.0, 0, 1.0);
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
    var smp = try Sampler.init(testing.allocator, 3, 99, 1.0, 0, 1.0);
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
    var a = try Sampler.init(testing.allocator, 5, 42, 1.0, 0, 1.0);
    defer a.deinit(testing.allocator);
    for (&first) |*slot| slot.* = try a.sample(row);

    var b = try Sampler.init(testing.allocator, 5, 42, 1.0, 0, 1.0);
    defer b.deinit(testing.allocator);
    for (first) |want| try testing.expectEqual(want, try b.sample(row));

    // and a different seed has to diverge somewhere in twelve draws
    var c = try Sampler.init(testing.allocator, 5, 43, 1.0, 0, 1.0);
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
    var smp = try Sampler.init(testing.allocator, 5, 5, 1.0, 0, 1.0);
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

    var cold = try Sampler.init(testing.allocator, 4, 2024, 0.25, 0, 1.0);
    defer cold.deinit(testing.allocator);
    var hot = try Sampler.init(testing.allocator, 4, 2024, 4.0, 0, 1.0);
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
    var smp = try Sampler.init(testing.allocator, 4, 1, 1.0, 0, 1.0);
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
    var smp = try Sampler.init(testing.allocator, 50257, 0, 1.0, 0, 1.0);
    defer smp.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 50257), smp.probs.len);
    try testing.expectEqual(@as(f32, 1.0), smp.temperature);
}

// logits of ln(p) softmax back to exactly p, so the expectations below are
// readable numbers rather than whatever softmax happens to produce
const p60 = [_]f32{ -0.5108256, -1.2039728, -2.3025851 }; // 0.6, 0.3, 0.1

test "top-k: tokens past k are never picked" {
    var smp = try Sampler.init(testing.allocator, 5, 11, 1.0, 2, 1.0);
    defer smp.deinit(testing.allocator);

    var logits = [_]f32{ 5, 4, 3, 2, 1 };
    const row = try rowOf(&logits);

    var hits = [_]u32{ 0, 0, 0, 0, 0 };
    for (0..5_000) |_| hits[try smp.sample(row)] += 1;

    try testing.expect(hits[0] > 0 and hits[1] > 0);
    try testing.expectEqual(@as(u32, 0), hits[2]);
    try testing.expectEqual(@as(u32, 0), hits[3]);
    try testing.expectEqual(@as(u32, 0), hits[4]);
}

test "top-k of 1 is argmax, whatever the temperature" {
    var smp = try Sampler.init(testing.allocator, 4, 3, 2.5, 1, 1.0);
    defer smp.deinit(testing.allocator);

    var logits = [_]f32{ 1, 9, 2, 3 };
    const row = try rowOf(&logits);
    for (0..200) |_| try testing.expectEqual(@as(u64, 1), try smp.sample(row));
}

test "top-k beyond the vocabulary changes nothing" {
    // k = 99 on 3 tokens must behave as k = 0. the guard is k < n0
    var wide = try Sampler.init(testing.allocator, 3, 77, 1.0, 99, 1.0);
    defer wide.deinit(testing.allocator);
    var off = try Sampler.init(testing.allocator, 3, 77, 1.0, 0, 1.0);
    defer off.deinit(testing.allocator);

    var logits = p60;
    const row = try rowOf(&logits);
    for (0..100) |_| try testing.expectEqual(try off.sample(row), try wide.sample(row));
}

test "top-p keeps the smallest set that reaches p" {
    // probabilities are 0.6, 0.3, 0.1. running totals 0.6, 0.9, 1.0
    var logits = p60;
    const row = try rowOf(&logits);

    // p = 0.5: the first token alone already passes it
    var tight = try Sampler.init(testing.allocator, 3, 9, 1.0, 0, 0.5);
    defer tight.deinit(testing.allocator);
    for (0..200) |_| try testing.expectEqual(@as(u64, 0), try tight.sample(row));

    // p = 0.85: 0.6 is not enough, 0.9 is, so two survive and the third cannot
    var mid = try Sampler.init(testing.allocator, 3, 9, 1.0, 0, 0.85);
    defer mid.deinit(testing.allocator);
    var hits = [_]u32{ 0, 0, 0 };
    for (0..5_000) |_| hits[try mid.sample(row)] += 1;
    try testing.expect(hits[0] > 0 and hits[1] > 0);
    try testing.expectEqual(@as(u32, 0), hits[2]);
}

test "the survivors keep their ratio, so the dart is scaled by cum" {
    // 0.6 and 0.3 survive, summing to 0.9. they must come out 2:1, which is
    // 0.667 and 0.333, not 0.6 and 0.3 with 0.1 of the darts falling off the end
    var smp = try Sampler.init(testing.allocator, 3, 2718, 1.0, 2, 1.0);
    defer smp.deinit(testing.allocator);

    var logits = p60;
    const row = try rowOf(&logits);

    var hits = [_]u32{ 0, 0, 0 };
    const draws = 40_000;
    for (0..draws) |_| hits[try smp.sample(row)] += 1;

    const share0 = @as(f64, @floatFromInt(hits[0])) / draws;
    try testing.expect(share0 > 0.655 and share0 < 0.680);
    try testing.expectEqual(@as(u32, 0), hits[2]);
}

test "top-k and top-p: the tighter one binds" {
    var logits = p60;
    const row = try rowOf(&logits);

    // k = 1 is tighter than p = 0.99, so one survivor
    var k_wins = try Sampler.init(testing.allocator, 3, 5, 1.0, 1, 0.99);
    defer k_wins.deinit(testing.allocator);
    for (0..100) |_| try testing.expectEqual(@as(u64, 0), try k_wins.sample(row));

    // p = 0.5 is tighter than k = 3, so again one survivor
    var p_wins = try Sampler.init(testing.allocator, 3, 5, 1.0, 3, 0.5);
    defer p_wins.deinit(testing.allocator);
    for (0..100) |_| try testing.expectEqual(@as(u64, 0), try p_wins.sample(row));
}

test "the crop never changes which tokens can appear" {
    // the cutoff is a bound, not a heuristic: cropping at (1-p)/(n-1) must
    // leave the reachable set identical to not cropping at all
    var logits = [_]f32{ 4, 3, 2, 1, 0, -20 };
    const row = try rowOf(&logits);

    var smp = try Sampler.init(testing.allocator, 6, 1991, 1.0, 0, 0.999);
    defer smp.deinit(testing.allocator);

    var hits = [_]u32{ 0, 0, 0, 0, 0, 0 };
    for (0..20_000) |_| hits[try smp.sample(row)] += 1;

    // the first five are all well above the cutoff and must all appear
    for (hits[0..5]) |h| try testing.expect(h > 0);
    // e^-24 is far below it, and far below what p = 0.999 would reach anyway
    try testing.expectEqual(@as(u32, 0), hits[5]);
}

test "top-p: the token that reaches p exactly is still inside" {
    // two equal logits softmax to exactly 0.5 and 0.5 in f32, so the running
    // total hits p dead on. > keeps both, >= would stop at the first
    var smp = try Sampler.init(testing.allocator, 2, 4242, 1.0, 0, 0.5);
    defer smp.deinit(testing.allocator);

    var logits = [_]f32{ 0, 0 };
    const row = try rowOf(&logits);

    var hits = [_]u32{ 0, 0 };
    for (0..2_000) |_| hits[try smp.sample(row)] += 1;
    try testing.expect(hits[0] > 0 and hits[1] > 0);
}
