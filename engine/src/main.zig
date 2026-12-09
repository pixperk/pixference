const std = @import("std");
const engine = @import("engine");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const arena: std.mem.Allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const print = std.debug.print;

    if (args.len < 3) {
        print("usage: engine <path to model.safetensors> <token id> [token id ...]\n", .{});
        print("  e.g. engine $PIX_WEIGHTS 1169 3797 3332     (\"the cat sat\")\n", .{});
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
        print("{s:24} {s:4} shape {any} bytes [{d}, {d}) at file offset {d}\n", .{
            name,
            @tagName(info.dtype),
            info.shape,
            info.begin,
            info.end,
            archive.data_start + info.begin,
        });
    }

    const bias = try archive.tensorF32("h.0.attn.c_attn.bias");
    print("\nh.0.attn.c_attn.bias: len {d}, first3 {d} {d} {d}\n", .{
        bias.len, bias[0], bias[1], bias[2],
    });

    // Build both tables from the shapes in the file's own header, so no
    // dimension is written down here. GPT-2 medium would need no change.
    const Tensor = engine.tensors.Tensor;
    const wte_info = archive.tensors.get("wte.weight") orelse {
        print("wte.weight is not in this file\n", .{});
        std.process.exit(1);
    };
    const wpe_info = archive.tensors.get("wpe.weight") orelse {
        print("wpe.weight is not in this file\n", .{});
        std.process.exit(1);
    };
    const wte = try Tensor.init(try archive.tensorF32("wte.weight"), wte_info.shape);
    const wpe = try Tensor.init(try archive.tensorF32("wpe.weight"), wpe_info.shape);
    const d = wte.shape[1];
    print("\nwte {any}  wpe {any}  width {d}\n", .{ wte.shape[0..2], wpe.shape[0..2], d });

    // token ids off the command line. a tokenizer replaces this later and
    // nothing else has to change.
    const ids = try arena.alloc(u64, args.len - 2);
    for (args[2..], 0..) |arg, i| {
        ids[i] = std.fmt.parseInt(u64, arg, 10) catch |err| {
            print("argument {d}, {s}, is not a token id: {s}\n", .{ i + 2, arg, @errorName(err) });
            std.process.exit(1);
        };
    }

    const x_buf = try arena.alloc(f32, ids.len * d);
    const x = engine.ops.embed(wte, wpe, ids, x_buf) catch |err| {
        print("embed failed: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };

    print("\nstage 0, wte[ids] + wpe[:T]   shape {any}\n", .{x.shape[0..2]});
    for (0..x.shape[0]) |i| {
        const r = try x.row(i);
        print("  pos {d:2}  token {d:6}   {d:12.6} {d:12.6} {d:12.6} {d:12.6}\n", .{
            i, ids[i], r.at(.{0}), r.at(.{1}), r.at(.{2}), r.at(.{3}),
        });
    }
}
