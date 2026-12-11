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
