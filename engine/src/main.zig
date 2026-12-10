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
    const d = wte.shape[1]; // the residual width, 768. read off the file, never typed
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

    const T = ids.len; // how many tokens this run is processing

    // stage 0: wte[id] + wpe[pos] -> the residual stream, (T, d)
    const x_buf = try arena.alloc(f32, T * d);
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

    // The only numbers in this file typed by hand. They live in config.json,
    // next to model.safetensors, and parsing it removes all of them. Nothing
    // here is derivable from the weights: the header gives shapes, and no
    // shape says how 768 splits into heads.
    const n_heads: u64 = 12; // config.json n_head
    const ln_eps: f32 = 1e-5; // config.json layer_norm_epsilon

    // stage 1: ln_1(x), each row to mean 0 variance 1 then gamma and beta.
    // eps stays a caller's argument so ops.zig never has to know a GPT-2 number.
    const g_info = archive.tensors.get("h.0.ln_1.weight") orelse {
        print("h.0.ln_1.weight is not in this file\n", .{});
        std.process.exit(1);
    };
    const b_info = archive.tensors.get("h.0.ln_1.bias") orelse {
        print("h.0.ln_1.bias is not in this file\n", .{});
        std.process.exit(1);
    };
    const ln_1_w = try Tensor.init(try archive.tensorF32("h.0.ln_1.weight"), g_info.shape);
    const ln_1_b = try Tensor.init(try archive.tensorF32("h.0.ln_1.bias"), b_info.shape);

    const ln_buf = try arena.alloc(f32, T * d);
    const x_ln = engine.ops.layernorm(x, ln_1_w, ln_1_b, ln_eps, ln_buf) catch |err| {
        print("layernorm failed: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };

    print("\nstage 1, ln_1(x)             shape {any}\n", .{x_ln.shape[0..2]});
    for (0..x_ln.shape[0]) |i| {
        const r = try x_ln.row(i);
        print("  pos {d:2}               {d:12.6} {d:12.6} {d:12.6} {d:12.6}\n", .{
            i, r.at(.{0}), r.at(.{1}), r.at(.{2}), r.at(.{3}),
        });
    }
    print("  pytorch row 0        {d:12.6} {d:12.6} {d:12.6} {d:12.6}\n", .{
        @as(f64, -0.042636), @as(f64, -0.115150), @as(f64, -0.029298), @as(f64, 0.024539),
    });

    // stage 2: x_ln @ c_attn + bias -> (T, 3d). Conv1D stores (in, out),
    // so the weight goes in as-is. no transpose.
    const qkv_weight_info = archive.tensors.get("h.0.attn.c_attn.weight") orelse {
        print("h.0.attn.c_attn.weight is not in this file\n", .{});
        std.process.exit(1);
    };

    const qkv_bias_info = archive.tensors.get("h.0.attn.c_attn.bias") orelse {
        print("h.0.attn.c_attn.bias is not in this file\n", .{});
        std.process.exit(1);
    };

    const c_attn_w = try Tensor.init(try archive.tensorF32("h.0.attn.c_attn.weight"), qkv_weight_info.shape);
    const c_attn_b = try Tensor.init(try archive.tensorF32("h.0.attn.c_attn.bias"), qkv_bias_info.shape);

    const qkv_buf = try arena.alloc(f32, T * c_attn_w.shape[1]);
    const qkv = engine.ops.matmul(x_ln, c_attn_w, qkv_buf) catch |err| {
        print("matmul failed: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };

    engine.ops.addBias(c_attn_b, qkv_buf) catch |err| {
        print("addBias failed: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };

    print("\nstage 2, c_attn -> qkv       shape {any}\n", .{qkv.shape[0..2]});
    for (0..qkv.shape[0]) |i| {
        const r = try qkv.row(i);
        print("  pos {d:2}               {d:12.6} {d:12.6} {d:12.6} {d:12.6}\n", .{
            i, r.at(.{0}), r.at(.{1}), r.at(.{2}), r.at(.{3}),
        });
    }
    print("  pytorch row 0        {d:12.6} {d:12.6} {d:12.6} {d:12.6}\n", .{
        @as(f64, 0.355993), @as(f64, -0.143703), @as(f64, -0.228663), @as(f64, -0.914539),
    });

    const score_buf = try arena.alloc(f32, n_heads * T * T);
    const probs_buf = try arena.alloc(f32, score_buf.len);
    const attent_out_buf = try arena.alloc(f32, T * d);

    // stages 5 and 6: q.k/sqrt(hd) for every (head, asker, askee), masked
    const scores = try engine.ops.scores(qkv, n_heads, score_buf);
    // stage 7: each asker's row becomes a distribution over the askees
    const probs = try engine.ops.softmax(scores, probs_buf);
    // stage 8: the weighted sum over v, the 12 heads merged back into (T, d)
    const attent_out = try engine.ops.attnOut(probs, qkv, attent_out_buf);

    print("\nstage 5 and 6, q.k scaled + mask   shape {any}, head 0\n", .{scores.shape[0..3]});
    for (0..T) |i| {
        print("  asker {d:2}            ", .{i});
        for (0..T) |j| print("{d:12.6}", .{scores.at(.{ 0, i, j })});
        print("\n", .{});
    }
    print("  pytorch asker 2      {d:12.6} {d:12.6} {d:12.6}\n", .{
        @as(f64, 0.724966), @as(f64, -0.508540), @as(f64, 0.507681),
    });

    print("\nstage 7, softmax                  shape {any}, head 0\n", .{probs.shape[0..3]});
    for (0..T) |i| {
        print("  asker {d:2}            ", .{i});
        var row_sum: f64 = 0;
        for (0..T) |j| {
            const w = probs.at(.{ 0, i, j });
            row_sum += w;
            print("{d:12.6}", .{w});
        }
        print("    sum {d:.6}\n", .{row_sum});
    }
    print("  pytorch asker 2      {d:12.6} {d:12.6} {d:12.6}\n", .{
        @as(f64, 0.477106), @as(f64, 0.138966), @as(f64, 0.383928),
    });

    print("\nstage 8, probs @ v, merged   shape {any}\n", .{attent_out.shape[0..2]});
    for (0..attent_out.shape[0]) |i| {
        const r = try attent_out.row(i);
        print("  pos {d:2}               {d:12.6} {d:12.6} {d:12.6} {d:12.6}\n", .{
            i, r.at(.{0}), r.at(.{1}), r.at(.{2}), r.at(.{3}),
        });
    }
    print("  pytorch row 0        {d:12.6} {d:12.6} {d:12.6} {d:12.6}\n", .{
        @as(f64, -0.047203), @as(f64, -0.045491), @as(f64, 0.146596), @as(f64, 0.001748),
    });
    // token 0 can only attend to itself, with weight exactly 1, so its output
    // is its own v vector. this line must match the one above it bit for bit.
    print("  v row 0, from qkv    {d:12.6} {d:12.6} {d:12.6} {d:12.6}\n", .{
        qkv.at(.{ 0, 2 * d }),     qkv.at(.{ 0, 2 * d + 1 }),
        qkv.at(.{ 0, 2 * d + 2 }), qkv.at(.{ 0, 2 * d + 3 }),
    });
}
