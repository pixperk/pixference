//! the cli: flags, token ids, and the generation loop.
//!
//! prefill once, then one token at a time. everything that computes
//! anything lives in model.zig and ops.zig.

const std = @import("std");
const engine = @import("engine");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    // a bump pointer that never frees. the process is the lifetime
    const arena: std.mem.Allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const print = std.debug.print;

    if (args.len < 3) usage();

    const tensor_path = args[1];
    const opt = try parseArgs(arena, args);
    // a bare tok/s is not comparable with anything, so every run says its terms
    print("seed {d}  temperature {d:.2}  top-k {d}  top-p {d:.2}  max-new {d}  threads {d}\n", .{
        opt.seed, opt.temperature, opt.top_k, opt.top_p, opt.max_new, opt.threads,
    });
    print("weights {s}  activations f32  batch 1  decode one token at a time\n", .{
        if (opt.quant) "q8_0 (32 weights a scale)" else "f32",
    });

    // the other roof: f32 fmas with nothing in memory left to wait for
    if (opt.flops) {
        const pool: ?*engine.pool.Pool = if (opt.threads > 1)
            try engine.pool.Pool.init(arena, opt.threads)
        else
            null;
        defer if (pool) |p| p.deinit();

        var c = FlopsCtx{
            .iters = 100_000_000,
            // not a literal, and under 1 so the chains settle instead of going inf
            .mul = 1.0 / @as(f32, @floatFromInt(args.len)),
            .sink = try arena.alloc(f32, opt.threads),
        };
        const t0 = std.Io.Clock.now(.awake, io);
        if (pool) |p| p.run(.{ .func = flopsJob, .ctx = &c }) else flopsJob(&c, 0, 1);
        const d = t0.durationTo(std.Io.Clock.now(.awake, io));

        const ms = @as(f64, @floatFromInt(d.toNanoseconds())) / 1e6;
        const flops = @as(f64, @floatFromInt(c.iters * CHAINS * LANES * 2 * opt.threads));
        var sink: f32 = 0;
        for (c.sink) |x| sink += x;
        print("flops: {d} threads ; {d:.2}ms ; {d:.1} GFLOP/s ; {d:.1} per thread ; sink = {d}\n", .{
            opt.threads, ms, flops / (ms * 1e6), flops / (ms * 1e6) / @as(f64, @floatFromInt(opt.threads)), sink,
        });
        return;
    }

    // what one fan-out and join costs. three dispatches a block is 36 a token,
    // a fused attention is 12, so the gap between those columns is the design
    if (opt.dispatch) {
        const ROUNDS = 100_000;
        var c = DispatchCtx{ .sink = try arena.alloc(u64, 32) };
        print("dispatch: empty job, {d} rounds an entry\n", .{ROUNDS});
        print("\n  threads   ns a round   us at 36 a token   us at 12 a token\n", .{});
        var sink: u64 = 0;
        for ([_]usize{ 1, 2, 3, 4, 6, 8, 12 }) |n| {
            const p = try engine.pool.Pool.init(arena, n);
            defer p.deinit();
            @memset(c.sink, 0);
            // one warm round, so the first gen bump is outside the clock
            p.run(.{ .func = dispatchJob, .ctx = &c });
            const t0 = std.Io.Clock.now(.awake, io);
            for (0..ROUNDS) |_| p.run(.{ .func = dispatchJob, .ctx = &c });
            const d = t0.durationTo(std.Io.Clock.now(.awake, io));
            const ns = @as(f64, @floatFromInt(d.toNanoseconds())) / @as(f64, @floatFromInt(ROUNDS));
            for (c.sink) |x| sink += x;
            print("  {d:7}   {d:10.0}   {d:16.1}   {d:16.1}\n", .{ n, ns, ns * 36 / 1000, ns * 12 / 1000 });
        }
        // a tight loop keeps every worker hot, so this is the floor, not the cost
        print("\n  empty job and hot spinning workers, so read it as a lower bound\n", .{});
        print("  sink = {d}\n\n", .{sink});
        return;
    }

    // the q8 inner loop's own roof, in weights a second, to compare with the
    // 220 g weights/s that 234 gb/s buys at 1.0625 bytes a weight
    if (opt.q8ops) {
        const pool: ?*engine.pool.Pool = if (opt.threads > 1)
            try engine.pool.Pool.init(arena, opt.threads)
        else
            null;
        defer if (pool) |p| p.deinit();

        const src = try arena.alloc(i8, 4096);
        for (src, 0..) |*q, k| q.* = @intCast(@as(i32, @intCast(k % 251)) - 125);

        var c = Q8Ctx{
            .iters = 20_000_000,
            .src = src,
            .sink = try arena.alloc(f32, opt.threads),
        };
        const t0 = std.Io.Clock.now(.awake, io);
        if (pool) |p| p.run(.{ .func = q8opsJob, .ctx = &c }) else q8opsJob(&c, 0, 1);
        const d = t0.durationTo(std.Io.Clock.now(.awake, io));

        const ms = @as(f64, @floatFromInt(d.toNanoseconds())) / 1e6;
        const w = @as(f64, @floatFromInt(c.iters * CHAINS * LANES * opt.threads));
        var sink: f32 = 0;
        for (c.sink) |x| sink += x;
        print("q8ops: {d} threads ; {d:.2}ms ; {d:.1} G weights/s ; {d:.1} per thread ; sink = {d}\n", .{
            opt.threads, ms, w / (ms * 1e6), w / (ms * 1e6) / @as(f64, @floatFromInt(opt.threads)), sink,
        });
        return;
    }

    // mmap, not read: the 548 MB is paged in on demand and every tensor below
    // is a view into it. hence align(1) and const all the way down
    var archive = engine.safetensors.open(arena, io, tensor_path) catch |err| {
        print("opening {s} failed with error {s}\n", .{ tensor_path, @errorName(err) });
        std.process.exit(1);
    };
    defer archive.deinit(io);

    // every weight read once, no matmul. cold is page faults, warm is RAM
    if (opt.bandwidth) {
        const data = archive.mmap.memory[archive.data_start..];
        // same bytes as f32. align(1): they start at 14291
        const all: []align(1) f32 = std.mem.bytesAsSlice(f32, data);
        const bytes = @as(f64, @floatFromInt(data.len));
        // 16 chains, enough that none of them is ever waiting
        for ([_][]const u8{ "cold x16", "warm x16" }) |pass| {
            const t0 = std.Io.Clock.now(.awake, io);
            var acc: [16]f32 = @splat(0);
            var i: usize = 0;
            while (i + 16 <= all.len) : (i += 16) {
                inline for (0..16) |j| acc[j] += all[i + j];
            }
            while (i < all.len) : (i += 1) acc[0] += all[i];
            const d = t0.durationTo(std.Io.Clock.now(.awake, io));
            var sum: f32 = 0;
            for (acc) |a| sum += a;
            const ms = @as(f64, @floatFromInt(d.toNanoseconds())) / 1e6;
            print("pass: {s} ; {d:.2}ms ; {d:.1} GB/s ; sum = {d}\n", .{ pass, ms, (bytes / (ms * 1e6)), sum });
        }

        // one chain, so every add waits for the one before it
        {
            const t0 = std.Io.Clock.now(.awake, io);
            var sum: f32 = 0;
            for (all) |x| sum += x;
            const d = t0.durationTo(std.Io.Clock.now(.awake, io));
            const ms = @as(f64, @floatFromInt(d.toNanoseconds())) / 1e6;
            print("pass: {s} ; {d:.2}ms ; {d:.1} GB/s ; sum = {d}\n", .{ "warm x1", ms, (bytes / (ms * 1e6)), sum });
        }
        return;
    }

    // shapes come from the file's header, so no dimension is written down
    // here. gpt-2 medium would need no change
    var mdl = try engine.model.Model.load(arena, &archive, io, tensor_path);
    defer mdl.deinit(arena);
    print("\nwte {any}  wpe {any}  width {d}  layers {d}\n", .{
        mdl.wte.shape[0..2], mdl.wpe.shape[0..2], mdl.d, mdl.conf.n_layer,
    });

    // every matmul weight to q8_0 in one pass, which also pages in all 548 MB
    if (opt.quant) {
        const t0 = std.Io.Clock.now(.awake, io);
        try mdl.quantize(arena);
        const d = t0.durationTo(std.Io.Clock.now(.awake, io));
        const slab = mdl.q.?.slab.len;
        print("quant: {d} weights ; {d} bytes ; {d:.2}ms\n", .{
            slab / 17 * 16, // 32 quants and one f16 scale is 17 bytes per 16 weights
            slab,
            @as(f64, @floatFromInt(d.toNanoseconds())) / 1e6,
        });
    }

    if (opt.quant_check) {
        const qm = mdl.q.?;
        const t0 = std.Io.Clock.now(.awake, io);
        print("\n  {s:<18} {s:>10} {s:>12} {s:>12} {s:>7}\n", .{ "tensor", "weights", "max abs", "mean abs", "over" });
        checkQ("wte", mdl.wte, qm.wte, false);
        for (mdl.blocks, qm.blocks, 0..) |b, qb, l| {
            var buf: [32]u8 = undefined;
            checkQ(try std.fmt.bufPrint(&buf, "h.{d}.attn_w", .{l}), b.attn_w, qb.attn_w, true);
            checkQ(try std.fmt.bufPrint(&buf, "h.{d}.attn_proj_w", .{l}), b.attn_proj_w, qb.attn_proj_w, true);
            checkQ(try std.fmt.bufPrint(&buf, "h.{d}.fc_w", .{l}), b.fc_w, qb.fc_w, true);
            checkQ(try std.fmt.bufPrint(&buf, "h.{d}.mlp_proj_w", .{l}), b.mlp_proj_w, qb.mlp_proj_w, true);
        }
        const d = t0.durationTo(std.Io.Clock.now(.awake, io));
        print("\n  checked in {d:.2}ms\n", .{@as(f64, @floatFromInt(d.toNanoseconds())) / 1e6});
        return;
    }

    // token ids off the command line. a tokenizer replaces parseArgs's number
    // reading later and nothing else has to change.
    const prompt_len = opt.n_prompt;
    const max_T = prompt_len + opt.max_new; // what the buffers are sized by
    const ids = opt.ids;

    var smp = try engine.sampler.Sampler.init(
        arena,
        mdl.wte.shape[0],
        opt.seed,
        opt.temperature,
        opt.top_k,
        opt.top_p,
    );
    defer smp.deinit(arena);

    // one wave of activations plus the kv cache, sized by max_T once
    var st = try engine.model.State.init(arena, &mdl, max_T);
    defer st.deinit(arena);

    const stop_token_id = mdl.conf.eos_token_id;

    // one pool for the whole run. 1 thread means no pool, so nothing spins
    const pool: ?*engine.pool.Pool = if (opt.threads > 1)
        try engine.pool.Pool.init(arena, opt.threads)
    else
        null;
    defer if (pool) |p| p.deinit();

    // teacher forced, one token at a time, so row t is the logits after
    // ids[0..t]. ref/gate.sh diffs these against pytorch's
    if (opt.score) |path| {
        const vocab: usize = @intCast(mdl.wte.shape[0]);
        const buf = try arena.alloc(f32, prompt_len * vocab);
        for (0..prompt_len) |t| {
            const row = try mdl.forward(&st, ids[t .. t + 1], t, pool);
            @memcpy(buf[t * vocab ..][0..vocab], row.data);
        }
        try std.Io.Dir.cwd().writeFile(io, .{
            .sub_path = path,
            .data = std.mem.sliceAsBytes(buf),
        });
        print("score: {d} positions x {d} logits -> {s}\n", .{ prompt_len, vocab, path });
        return;
    }

    // the whole prompt in one pass, filling the cache at 0..prompt_len
    var logits_row = try mdl.forward(&st, ids[0..prompt_len], 0, pool);

    // enabled after prefill, so the table is decode only
    if (opt.prof) engine.prof.enable(io);

    // decode timing, so a rate never depends on process start, the mmap, the
    // quantize pass or the drift pass. steps are counted, not assumed
    const dec0 = std.Io.Clock.now(.awake, io);
    var steps: u64 = 0;

    // ids[pos] is at position pos. one token in, one token out, cache grows
    var pos = prompt_len;
    while (pos < max_T) : (pos += 1) {
        const next = try smp.sample(logits_row);
        if (next == stop_token_id) break;
        print("\nnext token -> {d}\n", .{next});
        ids[pos] = next;
        // the guard skips one wasted pass on the last iteration
        if (pos + 1 < max_T) {
            logits_row = try mdl.forward(&st, ids[pos .. pos + 1], pos, pool);
            steps += 1;
        }
    }

    if (steps > 0) {
        const d = dec0.durationTo(std.Io.Clock.now(.awake, io));
        const ms = @as(f64, @floatFromInt(d.toNanoseconds())) / 1e6;
        print("\nspeed: {d:.3} ms a token ; {d:.1} tok/s ; {d} steps, positions {d}..{d}\n", .{
            ms / @as(f64, @floatFromInt(steps)),
            @as(f64, @floatFromInt(steps)) / ms * 1000,
            steps,
            prompt_len,
            prompt_len + steps - 1,
        });
    }

    // q8 moves the logits, so say by how much. after generation, not before:
    // a one second burst of forwards right before the timed loop moves the
    // clock state and skews the speed line it sits next to
    // one teacher forced pass over a fixed passage down each path, same
    // weights, same prompt. ref/gate.py reports this against pytorch
    if (opt.quant) {
        // 364 forwards that are not decode, so keep them out of the counters
        engine.prof.disable();
        defer if (opt.prof) engine.prof.enable(io);
        const passage = [_]u64{
            1026, 318, 257, 3872, 26208, 10810, 11, 326, 257, 2060, 582, 287,
            7797, 286, 257, 922, 15807, 11, 1276, 307, 287, 765, 286, 257,
            3656, 13, 2102, 1310, 1900, 262, 7666, 393, 5009, 286, 884, 257,
            582, 743, 307, 319, 465, 717, 8218, 257, 19495, 11, 428, 3872,
            318, 523, 880, 5969, 287, 262, 9017, 286, 262, 7346, 4172, 11,
            326, 339, 318, 3177, 355, 262, 43133, 3119, 286, 617, 530, 393,
            584, 286, 511, 14850, 13, 2011, 13674, 1770, 13, 14025, 316, 11,
            531, 465, 10846, 284, 683, 530, 1110, 11, 423, 345, 2982, 326,
            11692, 3245, 3250, 318, 1309, 379, 938, 30, 1770, 13, 14025, 316,
            8712, 326, 339, 550, 407, 13, 887, 340, 318, 11, 4504, 673,
            26, 329, 9074, 13, 5882, 468, 655, 587, 994, 11, 290, 673,
            1297, 502, 477, 546, 340, 13, 1770, 13, 14025, 316, 925, 645,
            3280, 13, 2141, 407, 345, 765, 284, 760, 508, 468, 2077, 340,
            30, 16896, 465, 3656, 33440, 306, 13, 921, 765, 284, 1560, 502,
            11, 290, 314, 423, 645, 19630, 284, 4854, 340, 13, 770, 373,
            17023, 1576, 13,
        };
        const t0 = std.Io.Clock.now(.awake, io);
        const saved = mdl.q;
        var ppl: [2]f64 = undefined;
        for (0..2) |path| {
            mdl.q = if (path == 0) null else saved; // 0 is the f32 answer key
            var ds = try engine.model.State.init(arena, &mdl, passage.len);
            defer ds.deinit(arena);
            var sum: f64 = 0;
            for (0..passage.len - 1) |t| {
                const row = try mdl.forward(&ds, passage[t .. t + 1], t, pool);
                // log softmax at the token that actually came next, in f64
                var mx: f32 = -std.math.inf(f32);
                for (row.data) |v| mx = @max(mx, v);
                var den: f64 = 0;
                for (row.data) |v| den += @exp(@as(f64, v - mx));
                sum += @as(f64, row.data[passage[t + 1]] - mx) - @log(den);
            }
            ppl[path] = @exp(-sum / @as(f64, @floatFromInt(passage.len - 1)));
        }
        mdl.q = saved;
        const d = t0.durationTo(std.Io.Clock.now(.awake, io));
        print("drift: {d} tokens ; ppl f32 {d:.4} ; q8 {d:.4} ; {d:.3}% ; {d:.0}ms\n", .{
            passage.len,
            ppl[0],
            ppl[1],
            (ppl[1] - ppl[0]) / ppl[0] * 100,
            @as(f64, @floatFromInt(d.toNanoseconds())) / 1e6,
        });
    }

    if (opt.prof) engine.prof.report(opt.threads, opt.quant, prompt_len);
}
const Tensor = engine.tensors.Tensor;

pub const CHAINS = 16; // enough in flight that no fma waits for the one before
pub const LANES = 4;

// dequantize one tensor out of the slab and diff it against the f32 it came
// from. a wrong window is garbage, not a small error, so this separates a
// carve bug from a quantizer bug before any kernel exists
fn checkQ(name: []const u8, src: Tensor, qt: engine.quant.Tensor, transposed: bool) void {
    const print = std.debug.print;
    var max_abs: f64 = 0;
    var sum_abs: f64 = 0;
    var over: usize = 0;

    // src is (K, N) f32. the slab is the same elements, or (N, K) of them, so
    // walk the slab's order and map each index back. 768x768 transposes to its
    // own shape, which is why the caller says rather than the shapes
    const K = src.shape[0];
    const N = src.shape[1];

    for (0..src.data.len / 32) |g| {
        var w: [32]f32 = undefined;
        for (0..32) |p| {
            const m = g * 32 + p;
            w[p] = if (transposed) src.data[(m % K) * N + m / K] else src.data[m];
        }
        var amax: f32 = 0;
        for (w) |x| amax = @max(amax, @abs(x));
        const d32 = amax / 127;
        const d16: f32 = @floatCast(qt.scales[g]);
        // the same bound the round trip test asserts: half a step, plus the
        // shift between the f32 grid we rounded on and the f16 we store
        const limit: f64 = d32 / 2 + 127 * @abs(d16 - d32);
        for (w, 0..) |x, p| {
            const back = @as(f32, @floatFromInt(qt.q[g * 32 + p])) * d16;
            const e: f64 = @abs(back - x);
            max_abs = @max(max_abs, e);
            sum_abs += e;
            if (e > limit) over += 1;
        }
    }

    print("  {s:<18} {d:>10} {d:>12.8} {d:>12.8} {d:>7}\n", .{
        name, src.data.len, max_abs, sum_abs / @as(f64, @floatFromInt(src.data.len)), over,
    });
}

const FlopsCtx = struct {
    iters: usize,
    mul: f32,
    sink: []f32, // one slot a thread, so the chains cannot be dropped as dead
};

const DispatchCtx = struct {
    sink: []u64, // one slot a thread, so an empty job is not a dead store
};

// the smallest job a worker can be given: one write to its own slot
fn dispatchJob(ctx: *anyopaque, id: usize, n: usize) void {
    _ = n;
    const c: *DispatchCtx = @ptrCast(@alignCast(ctx));
    c.sink[id] += 1;
}

const Q8Ctx = struct {
    iters: usize,
    src: []const i8, // 4 kb, so every load is l1 and none is the weight stream
    sink: []f32,
};

fn q8opsJob(ctx: *anyopaque, id: usize, n: usize) void {
    _ = n;
    const c: *Q8Ctx = @ptrCast(@alignCast(ctx));
    c.sink[id] = q8Chain(c.src, c.iters);
}

// what the q8 inner loop costs per weight: a byte load, i8 to f32, one fma.
// the per-32 scalar temp*d is left out, it is under 1% of the work
fn q8Chain(src: []const i8, iters: usize) f32 {
    const V = @Vector(LANES, f32);
    const Q = @Vector(LANES, i8);
    const st: V = @splat(0.00193944); // one real temp*d, so nothing folds

    var acc: [CHAINS]V = undefined;
    inline for (0..CHAINS) |j| acc[j] = @splat(@as(f32, @floatFromInt(j)));

    const stride = CHAINS * LANES;
    const mask = 2048 - 1; // a mask, not a modulo, so no udiv lands in the loop
    for (0..iters) |i| {
        // a moving base, or llvm hoists the load and converts once
        const base = (i * stride) & mask;
        inline for (0..CHAINS) |j| {
            const q: Q = src[base + j * LANES ..][0..LANES].*;
            const f: V = @floatFromInt(q);
            acc[j] = @mulAdd(V, st, f, acc[j]);
        }
    }

    var total: V = @splat(0);
    inline for (0..CHAINS) |j| total += acc[j];
    return @reduce(.Add, total);
}

fn flopsJob(ctx: *anyopaque, id: usize, n: usize) void {
    _ = n;
    const c: *FlopsCtx = @ptrCast(@alignCast(ctx));
    c.sink[id] = flopChain(c.mul, c.iters);
}

fn flopChain(mul: f32, iters: usize) f32 {
    const V = @Vector(4, f32);
    const m: V = @splat(mul);
    var acc: [CHAINS]V = undefined;
    inline for (0..CHAINS) |j| acc[j] = @splat(@as(f32, @floatFromInt(j)));
    for (0..iters) |_| {
        inline for (0..CHAINS) |j| acc[j] = @mulAdd(V, m, m, acc[j]);
    }
    // consuming the chains is the only reason they are not dead code
    var total: V = @splat(0);
    inline for (0..CHAINS) |j| total += acc[j];
    return @reduce(.Add, total);
}

// defaults are roughly the common api ones. temperature 0 is greedy and
// reproduces ref/greedy.py exactly; top-k 0 and top-p 1 each turn that cut off
const Opts = struct {
    temperature: f32 = 1.0,
    top_k: usize = 40,
    top_p: f32 = 0.95,
    seed: u64 = 42,
    max_new: usize = 32,
    ids: []u64 = &.{}, // the prompt, then room for max_new more
    n_prompt: usize = 0,
    bandwidth: bool = false, // measure the mapping read speed, do not generate
    dispatch: bool = false, // time one pool fan-out and join, do not generate
    flops: bool = false, // measure the f32 fma roof, do not generate
    prof: bool = false, // per kernel timings, printed at exit
    score: ?[]const u8 = null, // every position's logits to this path, do not generate
    q8ops: bool = false, // time i8 to f32 plus fma, do not generate
    quant: bool = false, // q8_0 the matmul weights at load, then generate as usual
    quant_check: bool = false, // dequantize the slab and diff it against the f32, then exit
    threads: usize = 1, // total threads including main, 1 means no pool
};

fn usage() noreturn {
    const print = std.debug.print;
    print("usage: engine <model.safetensors> [options] <token id> [token id ...]\n\n", .{});
    print("  --temp F      sampling temperature, 0 is greedy     (default 1.0)\n", .{});
    print("  --top-k N     keep the N most likely, 0 is off      (default 40)\n", .{});
    print("  --top-p F     keep the smallest set summing to F    (default 0.95)\n", .{});
    print("  --seed N      rng seed, so a run can be repeated    (default 42)\n", .{});
    print("  --max-new N   how many tokens to generate           (default 32)\n", .{});
    print("  --bandwidth   time a read of the whole mapping, then exit\n", .{});
    print("  --flops       time f32 fmas out of l1, then exit\n", .{});
    print("  --dispatch    time one pool fan-out and join, then exit\n", .{});
    print("  --q8ops       time i8 to f32 plus fma out of l1, then exit\n", .{});
    print("  --quant       q8_0 the matmul weights at load                 (slower start)\n", .{});
    print("  --quant-check q8_0 then diff every tensor against the f32, then exit\n", .{});
    print("  --prof        per kernel timings, printed at exit\n", .{});
    print("  --score P     every position's logits to P, teacher forced, then exit\n", .{});
    print("  --threads N   total threads including main, 1 is serial  (default 1)\n\n", .{});
    print("  engine $PIX_WEIGHTS --temp 0 1169 3797 3332    (\"the cat sat\", greedy)\n", .{});
    std.process.exit(1);
}

// two passes: the first reads the flags and counts the bare numbers, because
// the ids buffer is sized by n_prompt + max_new and max_new is itself a flag.
fn parseArgs(gpa: std.mem.Allocator, args: []const [:0]const u8) !Opts {
    const print = std.debug.print;
    var o = Opts{};

    var i: usize = 2;
    while (i < args.len) {
        const a = args[i];
        if (!std.mem.startsWith(u8, a, "--")) {
            o.n_prompt += 1;
            i += 1;
            continue;
        }
        // the flags that take no value, handled before the check below
        if (std.mem.eql(u8, a, "--bandwidth")) {
            o.bandwidth = true;
            i += 1;
            continue;
        }
        if (std.mem.eql(u8, a, "--flops")) {
            o.flops = true;
            i += 1;
            continue;
        }
        if (std.mem.eql(u8, a, "--dispatch")) {
            o.dispatch = true;
            i += 1;
            continue;
        }
        if (std.mem.eql(u8, a, "--q8ops")) {
            o.q8ops = true;
            i += 1;
            continue;
        }
        if (std.mem.eql(u8, a, "--quant")) {
            o.quant = true;
            i += 1;
            continue;
        }
        if (std.mem.eql(u8, a, "--quant-check")) {
            o.quant_check = true;
            i += 1;
            continue;
        }
        if (std.mem.eql(u8, a, "--prof")) {
            o.prof = true;
            i += 1;
            continue;
        }
        if (i + 1 >= args.len) {
            print("{s} needs a value\n\n", .{a});
            usage();
        }
        const v = args[i + 1];
        if (std.mem.eql(u8, a, "--temp")) {
            o.temperature = std.fmt.parseFloat(f32, v) catch usage();
        } else if (std.mem.eql(u8, a, "--top-k")) {
            o.top_k = std.fmt.parseInt(usize, v, 10) catch usage();
        } else if (std.mem.eql(u8, a, "--top-p")) {
            o.top_p = std.fmt.parseFloat(f32, v) catch usage();
        } else if (std.mem.eql(u8, a, "--seed")) {
            o.seed = std.fmt.parseInt(u64, v, 10) catch usage();
        } else if (std.mem.eql(u8, a, "--max-new")) {
            o.max_new = std.fmt.parseInt(usize, v, 10) catch usage();
        } else if (std.mem.eql(u8, a, "--threads")) {
            o.threads = std.fmt.parseInt(usize, v, 10) catch usage();
        } else if (std.mem.eql(u8, a, "--score")) {
            o.score = v;
        } else {
            print("unknown option {s}\n\n", .{a});
            usage();
        }
        i += 2;
    }

    if (o.n_prompt == 0 and !o.bandwidth and !o.flops and !o.q8ops) {
        print("no token ids given\n\n", .{});
        usage();
    }
    if (o.max_new == 0) {
        print("--max-new must be at least 1\n\n", .{});
        usage();
    }
    if (o.threads == 0) {
        print("--threads must be at least 1\n\n", .{});
        usage();
    }
    if (o.quant_check) o.quant = true; // nothing to check without the slab

    o.ids = try gpa.alloc(u64, o.n_prompt + o.max_new);
    var n: usize = 0;
    i = 2;
    while (i < args.len) {
        if (std.mem.startsWith(u8, args[i], "--")) {
            const valueless = std.mem.eql(u8, args[i], "--bandwidth") or
                std.mem.eql(u8, args[i], "--prof") or std.mem.eql(u8, args[i], "--flops") or
                std.mem.eql(u8, args[i], "--q8ops") or std.mem.eql(u8, args[i], "--quant") or
                std.mem.eql(u8, args[i], "--quant-check");
            i += if (valueless) 1 else 2;
            continue;
        }
        o.ids[n] = std.fmt.parseInt(u64, args[i], 10) catch |err| {
            print("{s} is not a token id: {s}\n\n", .{ args[i], @errorName(err) });
            usage();
        };
        n += 1;
        i += 1;
    }
    return o;
}
