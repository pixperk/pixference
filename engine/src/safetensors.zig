//! The safetensors container format, and nothing else.
//!
//! Layout of a .safetensors file:
//!
//!     [ 8 bytes ][ N bytes of JSON ][ the rest: packed tensor bytes ]
//!       u64 LE N   the header         offsets in the header are
//!                                     relative to byte 8 + N
//!
//! This file knows about header lengths, dtype strings and byte ranges.
//! It must not learn that `wte.weight` exists or that 768 is a special
//! number. That belongs a layer up, so this stays reusable for any model.

const std = @import("std");
const Io = std.Io;
const Table = std.array_hash_map.String(TensorInfo);

pub const Archive = struct {
    file: Io.File,
    mmap: Io.File.MemoryMap,
    header: []const u8,
    data_start: usize,

    arena: std.heap.ArenaAllocator,
    tensors: Table,

    pub fn deinit(self: *Archive, io: Io) void {
        self.arena.deinit();
        self.mmap.destroy(io);
        self.file.close(io);
    }
};

pub const DType = enum {
    F32,

    pub fn size(self: DType) usize {
        return switch (self) {
            .F32 => 4,
        };
    }
};

pub const TensorInfo = struct { dtype: DType, shape: []const usize, begin: u64, end: u64 };

const JsonEntry = struct {
    dtype: []const u8,
    shape: []const u64,
    data_offsets: [2]u64,
};

pub fn open(gpa: std.mem.Allocator, io: Io, path: []const u8) !Archive {
    const current_dir = Io.Dir.cwd();
    const file = try current_dir.openFile(io, path, .{ .mode = .read_only, .allow_directory = false });
    errdefer file.close(io);
    const file_st = try file.stat(io);

    var mmap = try file.createMemoryMap(io, .{ .len = file_st.size, .protection = .{ .read = true, .write = false } });
    errdefer mmap.destroy(io);

    std.debug.assert(mmap.memory.len == file_st.size);

    if (mmap.memory.len < 8) return error.FileTooSmall;
    const header_size = std.mem.readInt(u64, mmap.memory[0..8], .little);

    if (header_size > mmap.memory.len - 8) return error.HeaderOutOfBounds; //not 8 + len to avoid overflow
    const metadata_len = 8 + header_size;

    const header = mmap.memory[8..metadata_len];
    if (header.len == 0 or header[0] != '{') return error.InvalidHeader;

    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();

    const tensors = try parseTensors(arena.allocator(), header);

    return Archive{ .file = file, .mmap = mmap, .header = header, .data_start = metadata_len, .arena = arena, .tensors = tensors };
}

fn parseTensors(gpa: std.mem.Allocator, header: []const u8) !Table {
    var table: Table = .empty;
    errdefer {
        free_keys(table, gpa);
        table.deinit(gpa);
    }

    const tree = try std.json.parseFromSlice(std.json.Value, gpa, header, .{});
    defer tree.deinit();

    const outer_map = tree.value.object;
    var it = outer_map.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        const val = entry.value_ptr.*;

        if (std.mem.eql(u8, key, "__metadata__")) continue;
        const w = try std.json.parseFromValue(JsonEntry, gpa, val, .{});
        defer w.deinit();

        const key_copy = try gpa.dupe(u8, key);
        errdefer gpa.free(key_copy);

        try table.put(
            gpa,
            key_copy,
            .{
                .dtype = std.meta.stringToEnum(DType, w.value.dtype) orelse return error.UnsupportedDType,
                .shape = try gpa.dupe(usize, w.value.shape),
                .begin = w.value.data_offsets[0],
                .end = w.value.data_offsets[1],
            },
        );
    }

    return table;
}

fn free_keys(table: Table, gpa: std.mem.Allocator) void {
    var it = table.iterator();
    while (it.next()) |entry| {
        gpa.free(entry.key_ptr.*);
        gpa.free(entry.value_ptr.shape);
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

/// A hand-written header with one tensor of each rank that appears in a real
/// GPT-2 file (1, 2 and 4), plus the `__metadata__` key that is not a tensor.
/// The offsets are contiguous and the byte ranges match shape * 4, so this
/// fixture also satisfies the validation checks that come next.
///
///   alpha  [4]        ->  4 floats * 4 =  16 bytes   [ 0, 16)
///   beta   [2,3]      ->  6 floats * 4 =  24 bytes   [16, 40)
///   mask   [1,1,2,2]  ->  4 floats * 4 =  16 bytes   [40, 56)
const sample_header =
    \\{"__metadata__":{"format":"pt"},
    \\ "alpha":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},
    \\ "beta":{"dtype":"F32","shape":[2,3],"data_offsets":[16,40]},
    \\ "mask":{"dtype":"F32","shape":[1,1,2,2],"data_offsets":[40,56]}}
;

/// `parseTensors` dupes every key and every shape out of the allocator it is
/// given. An `Archive` hands it an arena, so one `arena.deinit()` reclaims the
/// lot. A test hands it `std.testing.allocator` instead, precisely so a missed
/// free is reported, which means the test has to give each one back by hand.
fn freeTable(gpa: std.mem.Allocator, table: *Table) void {
    var it = table.iterator();
    while (it.next()) |entry| {
        gpa.free(entry.key_ptr.*);
        gpa.free(entry.value_ptr.shape);
    }
    table.deinit(gpa);
}

test "parseTensors: names, dtypes, shapes and offsets" {
    const gpa = std.testing.allocator;
    var table = try parseTensors(gpa, sample_header);
    defer freeTable(gpa, &table);

    try std.testing.expectEqual(@as(usize, 3), table.count());

    const alpha = table.get("alpha").?;
    try std.testing.expectEqual(DType.F32, alpha.dtype);
    try std.testing.expectEqualSlices(usize, &.{4}, alpha.shape);
    try std.testing.expectEqual(@as(u64, 0), alpha.begin);
    try std.testing.expectEqual(@as(u64, 16), alpha.end);

    const beta = table.get("beta").?;
    try std.testing.expectEqualSlices(usize, &.{ 2, 3 }, beta.shape);
    try std.testing.expectEqual(@as(u64, 16), beta.begin);
    try std.testing.expectEqual(@as(u64, 40), beta.end);

    const mask = table.get("mask").?;
    try std.testing.expectEqualSlices(usize, &.{ 1, 1, 2, 2 }, mask.shape);
    try std.testing.expectEqual(@as(u64, 40), mask.begin);
    try std.testing.expectEqual(@as(u64, 56), mask.end);
}

test "parseTensors: __metadata__ is skipped, not stored as a tensor" {
    const gpa = std.testing.allocator;
    var table = try parseTensors(gpa, sample_header);
    defer freeTable(gpa, &table);

    try std.testing.expect(table.get("__metadata__") == null);
}

test "parseTensors: every shape and offset survives the parse" {
    // shape * dtype size must equal the byte range, on every entry.
    // This is the identity that catches a corrupt or hand-edited header.
    const gpa = std.testing.allocator;
    var table = try parseTensors(gpa, sample_header);
    defer freeTable(gpa, &table);

    var it = table.iterator();
    while (it.next()) |entry| {
        const info = entry.value_ptr.*;
        var n: usize = 1;
        for (info.shape) |d| n *= d;
        try std.testing.expectEqual(n * info.dtype.size(), info.end - info.begin);
    }
}

test "parseTensors: an unknown dtype is rejected" {
    const gpa = std.testing.allocator;
    const bad =
        \\{"x":{"dtype":"BF16","shape":[2],"data_offsets":[0,8]}}
    ;
    try std.testing.expectError(error.UnsupportedDType, parseTensors(gpa, bad));
}

test "parseTensors: a bad dtype AFTER a good one must not leak" {
    // The first entry is duped into the table, then the second fails. Whatever
    // was already allocated has to be released on the way out.
    const gpa = std.testing.allocator;
    const bad =
        \\{"good":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},
        \\ "bad":{"dtype":"BF16","shape":[2],"data_offsets":[8,16]}}
    ;
    try std.testing.expectError(error.UnsupportedDType, parseTensors(gpa, bad));
}
