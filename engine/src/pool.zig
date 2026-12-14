//! a fixed set of worker threads, spawned once at startup.
//!
//! spawn plus join costs 75 us for five threads, and a decode token makes
//! 49 matmul calls, so threads made per call would cost more than they save.

const std = @import("std");

const Job = struct {
    func: *const fn (ctx: *anyopaque, id: usize, n: usize) void,
    ctx: *anyopaque,
};

pub const Pool = struct {
    gpa: std.mem.Allocator,
    threads: []std.Thread,
    n: usize, // threads including main, so threads.len is n - 1
    // bumped once per job; a worker compares it against its own last
    gen: std.atomic.Value(u64) = .init(0),
    // published behind gen's release store, so it needs no atomic of its own
    job: ?Job = null,
    // monotonic, never reset: no window where it holds the wrong round's count
    done: std.atomic.Value(u64) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    target: u64 = 0,
    // the k-split's n private output slabs, grown on demand and reused every call
    scratch: []f32 = &.{},

    pub fn init(gpa: std.mem.Allocator, n: usize) !*Pool {
        if (n == 0) return error.invalidSize;
        const pool = try gpa.create(Pool);
        errdefer gpa.destroy(pool);
        const threads = try gpa.alloc(std.Thread, n - 1);
        errdefer gpa.free(threads);
        // filled in before any spawn: a worker reads stop as its first act
        pool.* = .{ .gpa = gpa, .threads = threads, .n = n };

        var spawned: usize = 0;
        // the ones already up are live and spinning, so stop them before unwinding
        errdefer {
            pool.stop.store(true, .release);
            for (threads[0..spawned]) |th| th.join();
        }
        while (spawned < threads.len) : (spawned += 1) {
            const handle = try std.Thread.spawn(.{}, worker, .{ pool, spawned + 1 });
            pool.threads[spawned] = handle;
        }

        return pool;
    }

    // one slice of every job, until deinit raises stop
    fn worker(self: *Pool, id: usize) void {
        var my_gen: u64 = 0;
        while (true) {
            // nothing has happened yet: not stopped, and gen unchanged
            while (!self.stop.load(.acquire) and self.gen.load(.acquire) == my_gen) {
                std.atomic.spinLoopHint();
            }
            if (self.stop.load(.acquire)) return;
            // claiming a job is purely local, which is why it cannot race
            my_gen = self.gen.load(.acquire);
            const job = self.job.?;
            job.func(job.ctx, id, self.n);
            _ = self.done.fetchAdd(1, .release);
        }

        return;
    }

    pub fn deinit(self: *Pool) void {
        // stop before join: a worker only returns once the flag is set
        self.stop.store(true, .release);
        for (self.threads) |th| {
            th.join();
        }
        self.gpa.free(self.threads);
        self.gpa.free(self.scratch);
        self.gpa.destroy(self);
    }

    // never shrinks, and the old contents are scrap, so free then alloc beats realloc
    pub fn scratchFor(self: *Pool, floats: usize) ![]f32 {
        if (self.scratch.len < floats) {
            self.gpa.free(self.scratch);
            self.scratch = &.{};
            self.scratch = try self.gpa.alloc(f32, floats);
        }
        return self.scratch[0..floats];
    }

    pub fn run(self: *Pool, job: Job) void {
        // before the bump: the release store below is what publishes it. no test catches this
        self.job = job;
        self.target += self.n - 1;
        _ = self.gen.fetchAdd(1, .release);
        job.func(job.ctx, 0, self.n); //main
        while (self.done.load(.acquire) < self.target) std.atomic.spinLoopHint();
    }
};

test "pool: n of 4 spawns 3 workers and exits" {
    const p = try Pool.init(std.testing.allocator, 4);
    try std.testing.expectEqual(@as(usize, 3), p.threads.len);
    p.deinit();
}

test "pool: n of 1 spawns nothing, main is the only thread" {
    const p = try Pool.init(std.testing.allocator, 1);
    try std.testing.expectEqual(@as(usize, 0), p.threads.len);
    p.deinit();
}

test "pool: n of 0 is refused" {
    try std.testing.expectError(error.invalidSize, Pool.init(std.testing.allocator, 0));
}

test "pool: a thousand rounds, every slice accounted for" {
    const Shared = struct {
        hits: std.atomic.Value(u64) = .init(0),
        fn bump(ctx: *anyopaque, id: usize, n: usize) void {
            _ = id;
            _ = n;
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = self.hits.fetchAdd(1, .monotonic);
        }
    };

    for ([_]usize{ 1, 2, 4, 8 }) |n| {
        const p = try Pool.init(std.testing.allocator, n);
        defer p.deinit();
        var shared: Shared = .{};
        for (0..1000) |_| p.run(.{ .func = Shared.bump, .ctx = &shared });
        // n slices a round, main included. a leaky barrier lands short, and short by a different amount each run
        try std.testing.expectEqual(@as(u64, 1000 * n), shared.hits.load(.acquire));
    }
}

test "pool: run does not return before every slice is written" {
    const Shared = struct {
        buf: []usize,
        round: usize = 0,
        fn fill(ctx: *anyopaque, id: usize, n: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            // the same split matmulTSlice uses: no gaps, no overlap, remainder included
            const lo = id * self.buf.len / n;
            const hi = (id + 1) * self.buf.len / n;
            for (self.buf[lo..hi]) |*x| x.* = self.round;
        }
    };

    for ([_]usize{ 1, 3, 5 }) |n| {
        const p = try Pool.init(std.testing.allocator, n);
        defer p.deinit();
        // two contexts, alternating: a worker that reads last round's job writes
        // into the other buffer and leaves this one stale
        var bufs: [2][]usize = undefined;
        for (&bufs) |*b| b.* = try std.testing.allocator.alloc(usize, 50257);
        defer for (bufs) |b| std.testing.allocator.free(b);
        for (bufs) |b| @memset(b, 0);
        var shared: [2]Shared = .{ .{ .buf = bufs[0] }, .{ .buf = bufs[1] } };

        for (1..200) |r| {
            const cur = &shared[r % 2];
            cur.round = r;
            p.run(.{ .func = Shared.fill, .ctx = cur });
            // any stale slot means main read the buffer before a worker finished it
            for (cur.buf) |x| try std.testing.expectEqual(r, x);
        }
    }
}

test "pool: twenty rounds, no deadlock and no leak" {
    // testing.allocator fails the test on a leak, and a bad deinit order hangs here
    for (0..20) |_| {
        const p = try Pool.init(std.testing.allocator, 4);
        p.deinit();
    }
}
