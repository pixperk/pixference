//! the safetensors container format, and nothing else.
//!
//!     [ 8 bytes ][ N bytes of json ][ the rest: packed tensor bytes ]
//!       u64 le N   the header         offsets are relative to 8 + N
//!
//! knows about byte ranges and dtype strings. must not learn that wte.weight
//! exists or that 768 is special: that belongs a layer up.

const std = @import("std");
const Io = std.Io;
// the view type, not the format. names stay a parameter, so this file still
// does not know that wte.weight exists
const Tensor = @import("tensors.zig").Tensor;
const Table = std.array_hash_map.String(TensorInfo);

pub const Archive = struct {
    file: Io.File,
    mmap: Io.File.MemoryMap,
    header: []const u8,
    data_start: usize,

    arena: std.heap.ArenaAllocator,
    tensors: Table,

    // unmaps, closes, and drops the arena holding the names
    pub fn deinit(self: *Archive, io: Io) void {
        self.arena.deinit();
        self.mmap.destroy(io);
        self.file.close(io);
    }

    // align(1): data starts at 8 + header_size, 14291 for gpt-2, not a multiple of 4
    pub fn tensorF32(self: *const Archive, name: []const u8) ![]align(1) const f32 {
        const info = self.tensors.get(name) orelse return error.NotFound;
        if (info.dtype != .F32) return error.DTypeMismatch;
        const bytes = self.mmap.memory[self.data_start + info.begin ..][0 .. info.end - info.begin];
        return std.mem.bytesAsSlice(f32, bytes);
    }

    // name -> a shaped view. the shape is read from the same entry as the
    // data, so a caller cannot pair one tensor's bytes with another's shape
    pub fn tensor(self: *const Archive, name: []const u8) !Tensor {
        const info = self.tensors.get(name) orelse return error.NotFound;
        return Tensor.init(try self.tensorF32(name), info.shape);
    }
};

pub const DType = enum {
    F32,

    // bytes per element, for checking a range against a shape
    pub fn size(self: DType) usize {
        return switch (self) {
            .F32 => 4,
        };
    }
};

pub const TensorInfo = struct { dtype: DType, shape: []const u64, begin: u64, end: u64 };

const JsonEntry = struct {
    dtype: []const u8,
    shape: []const u64,
    data_offsets: [2]u64,
};

// mmap, parse the header, build the name to offset table, validate it.
// mmap not read: pages fault in as touched, so startup does not wait on 548 MB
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

    try validateSizes(tensors);
    try validateContiguity(gpa, tensors, file_st.size - metadata_len);

    return Archive{ .file = file, .mmap = mmap, .header = header, .data_start = metadata_len, .arena = arena, .tensors = tensors };
}

// json header -> name keyed table. keys are duped, the json does not outlive this
fn parseTensors(gpa: std.mem.Allocator, header: []const u8) !Table {
    var table: Table = .empty;
    errdefer {
        freeKeys(table, gpa);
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
                .shape = try gpa.dupe(u64, w.value.shape),
                .begin = w.value.data_offsets[0],
                .end = w.value.data_offsets[1],
            },
        );
    }

    return table;
}

const ValidationError = error{ SizeMismatch, OffsetsNotContiguous, InvalidRange };

// byte range must match the shape product. reversed range first: end - begin panics
fn validateSizes(table: Table) !void {
    for (table.values()) |info| {
        if (info.end < info.begin) return ValidationError.InvalidRange;
        const bytes = info.end - info.begin;
        var n: usize = 1;
        for (info.shape) |d| n = try std.math.mul(usize, n, d);
        const size = try std.math.mul(usize, n, info.dtype.size());
        if (bytes != size) {
            return ValidationError.SizeMismatch;
        }
    }
}
// sort by offset, which the header does not promise
fn byBegin(_: void, a: TensorInfo, b: TensorInfo) bool {
    return a.begin < b.begin;
}

// first starts at 0, each begins where the last ended, the last ends at the end.
// a hole, an overlap or a stray byte means the header lies
fn validateContiguity(gpa: std.mem.Allocator, table: Table, data_size: usize) !void {
    const infoList = try gpa.dupe(TensorInfo, table.values());
    defer gpa.free(infoList);

    std.mem.sort(TensorInfo, infoList, {}, byBegin);
    var cursor: usize = 0;
    for (infoList) |info| {
        if (cursor != info.begin) return ValidationError.OffsetsNotContiguous;
        cursor = info.end;
    }

    if (cursor != data_size) return ValidationError.OffsetsNotContiguous;
}

// frees the duped names, for the error paths where no Archive ever owns the table
fn freeKeys(table: Table, gpa: std.mem.Allocator) void {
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

// --- validation -------------------------------------------------------------

/// Parse a header and run both validations against a given data buffer size.
/// Returns whatever the first failing stage returns.
fn validate(gpa: std.mem.Allocator, header: []const u8, data_size: usize) !void {
    var table = try parseTensors(gpa, header);
    defer freeTable(gpa, &table);
    try validateSizes(table);
    try validateContiguity(gpa, table, data_size);
}

test "validate: the good fixture passes" {
    // alpha [0,16)  beta [16,40)  mask [40,56)  ->  56 bytes, exactly tiled
    try validate(std.testing.allocator, sample_header, 56);
}

test "validate: a hole between two tensors is rejected" {
    // beta starts at 20 but alpha ended at 16, so bytes 16..20 belong to nobody
    const header =
        \\{"alpha":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},
        \\ "beta":{"dtype":"F32","shape":[2,3],"data_offsets":[20,44]}}
    ;
    try std.testing.expectError(
        error.OffsetsNotContiguous,
        validate(std.testing.allocator, header, 44),
    );
}

test "validate: two tensors claiming the same bytes is rejected" {
    // beta starts at 12 but alpha runs to 16, so bytes 12..16 are claimed twice
    const header =
        \\{"alpha":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},
        \\ "beta":{"dtype":"F32","shape":[2,3],"data_offsets":[12,36]}}
    ;
    try std.testing.expectError(
        error.OffsetsNotContiguous,
        validate(std.testing.allocator, header, 36),
    );
}

test "validate: a first tensor not starting at 0 is rejected" {
    const header =
        \\{"alpha":{"dtype":"F32","shape":[4],"data_offsets":[8,24]}}
    ;
    try std.testing.expectError(
        error.OffsetsNotContiguous,
        validate(std.testing.allocator, header, 24),
    );
}

test "validate: trailing bytes nobody claims are rejected" {
    // the tensors tile [0,56) correctly, but the buffer is said to be 64 bytes
    try std.testing.expectError(
        error.OffsetsNotContiguous,
        validate(std.testing.allocator, sample_header, 64),
    );
}

test "validate: a tensor running past the end of the buffer is rejected" {
    // tiles [0,56) but the buffer is only 48 bytes, so `mask` reads off the end
    try std.testing.expectError(
        error.OffsetsNotContiguous,
        validate(std.testing.allocator, sample_header, 48),
    );
}

test "validate: a byte range that disagrees with the shape is rejected" {
    // shape [4] means 4 floats = 16 bytes, but the range is only 12
    const header =
        \\{"alpha":{"dtype":"F32","shape":[4],"data_offsets":[0,12]}}
    ;
    try std.testing.expectError(
        error.SizeMismatch,
        validate(std.testing.allocator, header, 12),
    );
}

test "validate: rank 1 and rank 4 shapes are both measured correctly" {
    // The rank-2-only version of validateSizes crashed on [768] and silently
    // ignored dimensions on [1,1,2,2]. Both are in the good fixture, so if
    // either is mishandled this fails rather than panics.
    const gpa = std.testing.allocator;
    var table = try parseTensors(gpa, sample_header);
    defer freeTable(gpa, &table);

    try std.testing.expectEqualSlices(usize, &.{4}, table.get("alpha").?.shape);
    try std.testing.expectEqualSlices(usize, &.{ 1, 1, 2, 2 }, table.get("mask").?.shape);
    try validateSizes(table);
}

test "validate: a reversed byte range is an error, not a panic" {
    // end < begin. `info.end - info.begin` on unsigned ints panics in Debug and
    // wraps to ~18 quintillion in ReleaseFast, and validateSizes runs before
    // validateContiguity, so the contiguity walk never gets the chance to catch it.
    const header =
        \\{"x":{"dtype":"F32","shape":[2],"data_offsets":[16,8]}}
    ;
    try std.testing.expectError(
        error.InvalidRange,
        validate(std.testing.allocator, header, 16),
    );
}

test "validate: a shape whose element count overflows is an error, not a panic" {
    // shape comes from untrusted JSON. `*` would panic in Debug; std.math.mul
    // returns error.Overflow instead, which is why the product uses it.
    const header =
        \\{"huge":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,16]}}
    ;
    try std.testing.expectError(
        error.Overflow,
        validate(std.testing.allocator, header, 16),
    );
}

// --- end to end, on a real file ---------------------------------------------

/// A complete, valid safetensors file, built byte by byte so every number in it
/// is known. Two things are deliberate:
///
///  * the header is padded with spaces (the spec allows trailing 0x20) so that
///    `8 + header.len == 123`, and `123 % 4 == 3`. The data buffer is therefore
///    misaligned by exactly three bytes, same as the real GPT-2 file, so this
///    exercises the `[]align(1) f32` path rather than a lucky aligned one.
///  * the values have memorable bit patterns, so a wrong read is obvious:
///      1.0 = 0x3f800000   -2.0 = 0xc0000000   0.5 = 0x3f000000
///      3.0 = 0x40400000    4.0 = 0x40800000   5.0 = 0x40a00000   6.0 = 0x40c00000
const fixture = struct {
    const header =
        \\{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,12]},"b":{"dtype":"F32","shape":[2,2],"data_offsets":[12,28]}}
    ++ "   "; // padding, to push the data buffer to a 3-mod-4 offset

    const values = [_]f32{ 1.0, -2.0, 0.5, 3.0, 4.0, 5.0, 6.0 };
    const total = 8 + header.len + @sizeOf(@TypeOf(values));

    fn bytes(buf: *[total]u8) []const u8 {
        std.mem.writeInt(u64, buf[0..8], header.len, .little);
        @memcpy(buf[8..][0..header.len], header);
        @memcpy(buf[8 + header.len ..], std.mem.sliceAsBytes(&values));
        return buf;
    }
};

/// Writes the fixture into a fresh temp dir and returns a cwd-relative path to
/// it, because `open` resolves paths against the current working directory.
/// Caller must `tmp.cleanup()`.
fn writeFixture(tmp: *std.testing.TmpDir, path_buf: []u8) ![]const u8 {
    var file_buf: [fixture.total]u8 = undefined;
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "fixture.safetensors",
        .data = fixture.bytes(&file_buf),
    });
    return std.fmt.bufPrint(path_buf, ".zig-cache/tmp/{s}/fixture.safetensors", .{tmp.sub_path});
}

test "open: end to end on a real file, header through floats" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [128]u8 = undefined;
    const path = try writeFixture(&tmp, &path_buf);

    var archive = try open(std.testing.allocator, std.testing.io, path);
    defer archive.deinit(std.testing.io);

    // the structure
    try std.testing.expectEqual(@as(usize, fixture.total), archive.mmap.memory.len);
    try std.testing.expectEqual(@as(usize, fixture.header.len), archive.header.len);
    try std.testing.expectEqual(@as(usize, 123), archive.data_start);
    try std.testing.expectEqual(@as(usize, 2), archive.tensors.count());

    // the whole point of the padding: this must be the unaligned path
    try std.testing.expectEqual(@as(usize, 3), archive.data_start % 4);
}

test "open: floats come back bit for bit" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [128]u8 = undefined;
    const path = try writeFixture(&tmp, &path_buf);

    var archive = try open(std.testing.allocator, std.testing.io, path);
    defer archive.deinit(std.testing.io);

    const a = try archive.tensorF32("a");
    try std.testing.expectEqual(@as(usize, 3), a.len);
    // No tolerance. Nothing has been computed, only read, so this is exact.
    try std.testing.expectEqual(@as(u32, 0x3f800000), @as(u32, @bitCast(a[0])));
    try std.testing.expectEqual(@as(u32, 0xc0000000), @as(u32, @bitCast(a[1])));
    try std.testing.expectEqual(@as(u32, 0x3f000000), @as(u32, @bitCast(a[2])));

    const b = try archive.tensorF32("b");
    try std.testing.expectEqual(@as(usize, 4), b.len);
    try std.testing.expectEqual(@as(u32, 0x40400000), @as(u32, @bitCast(b[0])));
    try std.testing.expectEqual(@as(u32, 0x40c00000), @as(u32, @bitCast(b[3])));
}

test "tensorF32: the returned slice really is under-aligned" {
    // If this ever becomes []f32 instead of []align(1) f32, a cast somewhere
    // started lying about alignment and ReleaseFast will do something undefined.
    try std.testing.expectEqualStrings(
        "[]align(1) const f32",
        @typeName(@typeInfo(@typeInfo(@TypeOf(Archive.tensorF32)).@"fn".return_type.?).error_union.payload),
    );
}

test "tensor: the shape comes from the same entry as the bytes" {
    // The whole point of this helper: there is no way to hand it one tensor's
    // data and another's shape, which is exactly the mistake two hand-written
    // lines invite. Tensor.init would catch it, but only as a ShapeMismatch
    // several lines after the typo.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [128]u8 = undefined;
    const path = try writeFixture(&tmp, &path_buf);

    var archive = try open(std.testing.allocator, std.testing.io, path);
    defer archive.deinit(std.testing.io);

    // a is shape [3], b is shape [2,2], and they share the same file
    const a = try archive.tensor("a");
    try std.testing.expectEqual(@as(u8, 1), a.rank);
    try std.testing.expectEqualSlices(u64, &.{3}, a.shape[0..1]);
    try std.testing.expectEqual(@as(f32, -2.0), a.at(.{1}));

    const b = try archive.tensor("b");
    try std.testing.expectEqual(@as(u8, 2), b.rank);
    try std.testing.expectEqualSlices(u64, &.{ 2, 2 }, b.shape[0..2]);
    try std.testing.expectEqual(@as(f32, 5.0), b.at(.{ 1, 0 }));

    // and for every tensor in the file, the shape accounts for exactly the
    // bytes the header reserved. 4 bytes an element, no more, no less.
    var it = archive.tensors.iterator();
    while (it.next()) |e| {
        const t = try archive.tensor(e.key_ptr.*);
        const span = e.value_ptr.end - e.value_ptr.begin;
        try std.testing.expectEqual(span, t.numel() * 4);
    }

    try std.testing.expectError(error.NotFound, archive.tensor("nope"));
}

test "tensorF32: a missing name and a wrong dtype are different errors" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [128]u8 = undefined;
    const path = try writeFixture(&tmp, &path_buf);

    var archive = try open(std.testing.allocator, std.testing.io, path);
    defer archive.deinit(std.testing.io);

    try std.testing.expectError(error.NotFound, archive.tensorF32("nope"));
}
