const std = @import("std");
const Io = std.Io;

const engine = @import("engine");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const arena: std.mem.Allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const print = std.debug.print;

    if (args.len < 2) {
        print("usage: <path to model.safetensors>\n", .{});
        std.process.exit(1);
    }

    const tensor_path = args[1];

    const current_dir = Io.Dir.cwd();
    const file = current_dir.openFile(io, tensor_path, .{ .mode = .read_only, .allow_directory = false }) catch |err| {
        print("opening file at path {s} failed with error {s}\n", .{ tensor_path, @errorName(err) });
        std.process.exit(1);
    };
    defer file.close(io);

    const file_st = try file.stat(io);
    print("file size: {d}\n", .{file_st.size});

    var mmap = try file.createMemoryMap(io, .{ .len = file_st.size, .protection = .{ .read = true, .write = false } });
    defer mmap.destroy(io);

    if (mmap.memory.len != file_st.size) {
        print("mmap size: {d} and file size: {d} differ\n", .{ mmap.memory.len, file_st.size });
        std.process.exit(1);
    }

    //get the header size
    const header_size = std.mem.readInt(u64, mmap.memory[0..8], .little);
    const metadata_len = 8 + header_size;

    print("header size is {d}\n", .{header_size});
    print("the data buffer size : {d}\n", .{file_st.size - metadata_len});
    print("{s}", .{mmap.memory[8..metadata_len]});
}
