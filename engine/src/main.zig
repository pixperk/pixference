const std = @import("std");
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

    var archive = engine.safetensors.open(arena, io, tensor_path) catch |err| {
        print("opening {s} failed with error {s}\n", .{ tensor_path, @errorName(err) });
        std.process.exit(1);
    };
    defer archive.deinit(io);

    print("file size: {d}\n", .{archive.mmap.memory.len});
    print("header size is {d}\n", .{archive.header.len});
    print("the data buffer size : {d}\n", .{archive.mmap.memory.len - archive.data_start});
    print("tensors: {d}\n", .{archive.tensors.count()});
    for ([_][]const u8{ "wte.weight", "ln_f.bias", "h.0.attn.c_attn.weight" }) |name| {
        const info = archive.tensors.get(name) orelse {
            print("{s}: NOT FOUND\n", .{name});
            continue;
        };
        print("{s:24} {s:4} shape {any:16} bytes [{d}, {d}) at file offset {d}\n", .{
            name,
            @tagName(info.dtype),
            info.shape,
            info.begin,
            info.end,
            archive.data_start + info.begin,
        });
        const bias = try archive.tensorF32("h.0.attn.c_attn.bias");
        print("h.0.attn.c_attn.bias: len {d}, first3 {d} {d} {d}\n", .{
            bias.len, bias[0], bias[1], bias[2],
        });
    }
}
