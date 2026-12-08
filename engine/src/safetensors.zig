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

pub const Archive = struct {
    file: Io.File,
    mmap: Io.File.MemoryMap,
    header: []const u8,
    data_start: usize,

    pub fn deinit(self: *Archive, io: Io) void {
        self.mmap.destroy(io);
        self.file.close(io);
    }
};

pub fn open(io: Io, path: []const u8) !Archive {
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

    return Archive{ .file = file, .mmap = mmap, .header = header, .data_start = metadata_len };
}

test "plumbing: tests in this file are reachable from root.zig" {
    // Throwaway. Delete it once there is a real test here.
    try std.testing.expect(true);
}
