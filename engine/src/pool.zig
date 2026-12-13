//! a fixed set of worker threads, spawned once at startup.
//!
//! spawn plus join costs 75 us for five threads, and a decode token makes
//! 49 matmul calls, so threads made per call would cost more than they save.

const std = @import("std");

pub const Pool = struct {
    gpa: std.mem.Allocator,
    threads: []std.Thread,
    n: usize, // threads including main, so threads.len is n - 1
    stop: std.atomic.Value(bool),

    pub fn init(gpa: std.mem.Allocator, n: usize) !*Pool {
        if (n == 0) return error.invalidSize;
        const pool = try gpa.create(Pool);
        errdefer gpa.destroy(pool);
        const threads = try gpa.alloc(std.Thread, n - 1);
        errdefer gpa.free(threads);
        // filled in before any spawn: a worker reads stop as its first act
        pool.* = .{ .gpa = gpa, .threads = threads, .n = n, .stop = std.atomic.Value(bool).init(false) };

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

    // spins until deinit raises stop. no work to hand out yet
    fn worker(self: *Pool, id: usize) void {
        _ = id;
        while (!self.stop.load(.acquire)) {
            std.atomic.spinLoopHint();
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
        self.gpa.destroy(self);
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

test "pool: twenty rounds, no deadlock and no leak" {
    // testing.allocator fails the test on a leak, and a bad deinit order hangs here
    for (0..20) |_| {
        const p = try Pool.init(std.testing.allocator, 4);
        p.deinit();
    }
}
