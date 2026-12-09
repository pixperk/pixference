//! Benchmarks, run with `zig build bench`. Always in ReleaseFast: timing a
//! Debug build measures the bounds checks, not the arithmetic.
//!
//! The numbers printed here are the baseline the speed work is measured
//! against, so they are only worth anything if they were recorded BEFORE any
//! optimisation. Keep them.

const std = @import("std");
const Io = std.Io;
const engine = @import("engine");
const Tensor = engine.tensors.Tensor;
const matmul = engine.ops.matmul;

fn ms(a: Io.Timestamp, b: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(a.durationTo(b).nanoseconds)) / 1e6;
}

/// One case: C(m,n) = A(m,k) @ B(k,n).
const Case = struct {
    name: []const u8,
    m: usize,
    k: usize,
    n: usize,
    reps: usize,
};

fn run(gpa: std.mem.Allocator, io: Io, c: Case) !void {
    const a_buf = try gpa.alloc(f32, c.m * c.k);
    defer gpa.free(a_buf);
    const b_buf = try gpa.alloc(f32, c.k * c.n);
    defer gpa.free(b_buf);
    const c_buf = try gpa.alloc(f32, c.m * c.n);
    defer gpa.free(c_buf);

    // anything non-zero and non-uniform; the values do not affect timing but
    // zeros can let a compiler or an FPU take shortcuts.
    for (a_buf, 0..) |*v, i| v.* = @floatFromInt(i % 7);
    for (b_buf, 0..) |*v, i| v.* = @floatFromInt(i % 5);

    const a = try Tensor.init(a_buf, &.{ c.m, c.k });
    const b = try Tensor.init(b_buf, &.{ c.k, c.n });

    _ = try matmul(a, b, c_buf); // warm up: fault the pages in, fill the caches

    const t0 = Io.Clock.now(.awake, io);
    for (0..c.reps) |_| _ = try matmul(a, b, c_buf);
    const t1 = Io.Clock.now(.awake, io);

    const per = ms(t0, t1) / @as(f64, @floatFromInt(c.reps));
    const flops = 2.0 * @as(f64, @floatFromInt(c.m * c.k * c.n));

    std.debug.print("{s:28} {d:4}x{d:4}x{d:4}  {d:9.3} ms  {d:7.2} GFLOP/s  ({d:8.2} MFLOP)\n", .{
        c.name, c.m, c.k, c.n, per, flops / (per / 1000.0) / 1e9, flops / 1e6,
    });

    std.mem.doNotOptimizeAway(c_buf[0]);
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = std.heap.page_allocator;

    std.debug.print("\nmatmul, naive, single threaded, no simd\n", .{});
    std.debug.print("{s:28} {s:14}  {s:12}  {s:14}\n", .{ "", "m x k x n", "per call", "" });

    // The shapes GPT-2 actually runs. 768 is the model width, 2304 is 3*768
    // (q, k and v fused), 3072 is the MLP hidden width.
    const cases = [_]Case{
        .{ .name = "decode, qkv projection", .m = 1, .k = 768, .n = 2304, .reps = 200 },
        .{ .name = "decode, mlp up", .m = 1, .k = 768, .n = 3072, .reps = 200 },
        .{ .name = "decode, logits", .m = 1, .k = 768, .n = 50257, .reps = 20 },
        .{ .name = "prefill 128, qkv projection", .m = 128, .k = 768, .n = 2304, .reps = 5 },
        .{ .name = "prefill 128, mlp up", .m = 128, .k = 768, .n = 3072, .reps = 5 },
        .{ .name = "square 512", .m = 512, .k = 512, .n = 512, .reps = 5 },
    };
    for (cases) |c| try run(gpa, io, c);
    std.debug.print("\n", .{});
}
