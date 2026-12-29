//! per kernel nanosecond totals, off unless --prof.
//!
//! a global, because threading a profiler through forward would change every
//! signature for a debug feature. one clock read per stage, not two: mark()
//! closes the previous stage and opens the next.

const std = @import("std");

pub const Stage = enum {
    embed,
    ln_1,
    qkv,
    qkv_bias,
    split,
    attention,
    scores,
    softmax,
    attn_out,
    attn_proj,
    attn_proj_bias,
    resid_1,
    ln_2,
    fc,
    fc_bias,
    gelu,
    mlp_proj,
    mlp_proj_bias,
    resid_2,
    ln_f,
    logits,
};

const n_stage = @typeInfo(Stage).@"enum".field_names.len;

var ns: [n_stage]u64 = @splat(0);
var hits: [n_stage]u64 = @splat(0);
var the_io: ?std.Io = null;

// until this is called every mark() is a load, a compare and a return
pub fn enable(io: std.Io) void {
    the_io = io;
}

// back to that load and return, for forwards that are not decode
pub fn disable() void {
    the_io = null;
}

pub const Lap = struct {
    last: i96,

    pub fn mark(self: *Lap, s: Stage) void {
        const io = the_io orelse return;
        const now = std.Io.Clock.now(.awake, io).nanoseconds;
        const i = @intFromEnum(s);
        ns[i] += @intCast(now - self.last);
        hits[i] += 1;
        self.last = now;
    }
};

pub fn begin() Lap {
    const io = the_io orelse return .{ .last = 0 };
    return .{ .last = std.Io.Clock.now(.awake, io).nanoseconds };
}

const Row = struct { stage: Stage, ns: u64, hits: u64 };

fn slowestFirst(_: void, a: Row, b: Row) bool {
    return a.ns > b.ns;
}

// one table, sorted, plus the share of the total so the eye goes to the top
pub fn report(threads: usize, q8: bool, start: u64) void {
    const print = std.debug.print;
    var rows: [n_stage]Row = undefined;
    var total: u64 = 0;
    for (0..n_stage) |i| {
        rows[i] = .{ .stage = @enumFromInt(i), .ns = ns[i], .hits = hits[i] };
        total += ns[i];
    }
    std.mem.sortUnstable(Row, &rows, {}, slowestFirst);

    const total_ms = @as(f64, @floatFromInt(total)) / 1e6;
    // logits runs once a forward pass, so its hit count is the decode steps
    const steps = hits[@intFromEnum(Stage.logits)];
    print("\n  decode only, batch 1, {s} weights, f32 activations, {d} threads\n", .{
        if (q8) "q8_0" else "f32", threads,
    });
    if (steps > 0) print("  {d} steps, positions {d}..{d}, {d:.3} ms a token in kernels\n", .{
        steps, start, start + steps - 1, total_ms / @as(f64, @floatFromInt(steps)),
    });
    print("\n  stage                   ms      share     calls     us/call\n", .{});
    for (rows) |r| {
        if (r.hits == 0) continue;
        const ms = @as(f64, @floatFromInt(r.ns)) / 1e6;
        const share = 100 * @as(f64, @floatFromInt(r.ns)) / @as(f64, @floatFromInt(total));
        const per = @as(f64, @floatFromInt(r.ns)) / @as(f64, @floatFromInt(r.hits)) / 1e3;
        print("  {s:<16} {d:9.2}   {d:6.2}%  {d:8}  {d:10.2}\n", .{ @tagName(r.stage), ms, share, r.hits, per });
    }
    print("  {s:<16} {d:9.2}\n\n", .{ "total", total_ms });
}
