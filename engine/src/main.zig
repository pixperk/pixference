//! one block of gpt-2, stage by stage, against ref/trace_output.txt.
//!
//! a flat script on purpose: when a stage is wrong the one above it is still
//! on screen. it becomes a forward() with reused buffers at twelve blocks.

const std = @import("std");
const engine = @import("engine");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    // a bump pointer that never frees. the process is the lifetime
    const arena: std.mem.Allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const print = std.debug.print;

    if (args.len < 3) {
        print("usage: engine <path to model.safetensors> <token id> [token id ...]\n", .{});
        print("  e.g. engine $PIX_WEIGHTS 1169 3797 3332     (\"the cat sat\")\n", .{});
        std.process.exit(1);
    }

    const tensor_path = args[1];

    // mmap, not read: the 548 MB is paged in on demand and every tensor below
    // is a view into it. hence align(1) and const all the way down
    var archive = engine.safetensors.open(arena, io, tensor_path) catch |err| {
        print("opening {s} failed with error {s}\n", .{ tensor_path, @errorName(err) });
        std.process.exit(1);
    };
    defer archive.deinit(io);

    // scaffolding from the parser days, not the model. first thing to delete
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

    // proves an under-aligned slice reads correctly off the mmap
    const bias = try archive.tensorF32("h.0.attn.c_attn.bias");
    print("\nh.0.attn.c_attn.bias: len {d}, first3 {d} {d} {d}\n", .{
        bias.len, bias[0], bias[1], bias[2],
    });

    // shapes come from the file's header, so no dimension is written down
    // here. gpt-2 medium would need no change
    const wte = try archive.tensor("wte.weight");
    const wpe = try archive.tensor("wpe.weight");
    const d = wte.shape[1]; // the residual width, 768, off the file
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

    const conf = try engine.conf.load(arena, io, tensor_path);
    const n_heads = conf.n_head;
    const ln_eps = conf.layer_norm_epsilon;

    // one set of scratch for the whole stack: every block has identical
    // shapes, so block 0's weights are the right thing to size by. allocating
    // per block would cost 12x this for no reason.
    const qkv_cols = (try archive.tensor("h.0.attn.c_attn.weight")).shape[1]; // 3d
    const hidden = (try archive.tensor("h.0.mlp.c_fc.weight")).shape[1]; // 4d
    const ln_buf = try arena.alloc(f32, T * d);
    const qkv_buf = try arena.alloc(f32, T * qkv_cols);
    const score_buf = try arena.alloc(f32, n_heads * T * T); // the T^2 one
    const probs_buf = try arena.alloc(f32, score_buf.len);
    const attent_out_buf = try arena.alloc(f32, T * d);
    const atten_proj_buf = try arena.alloc(f32, T * d);
    const ln_2_buf = try arena.alloc(f32, T * d);
    const fc_buf = try arena.alloc(f32, T * hidden);
    const gelu_buf = try arena.alloc(f32, T * hidden);
    const mlp_proj_buf = try arena.alloc(f32, T * d);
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

    // the twelve blocks. identical shapes, their own weights, one buffer set
    // between them: x_buf is the only thing that crosses a block boundary.
    for (0..conf.n_layer) |l| {
        const trace = l == 0; // only block 0 can be checked stage by stage
        // stage 1: ln_1(x), each row to mean 0 variance 1 then gamma and beta.
        // eps is a caller's argument so ops.zig never learns a gpt-2 number
        const ln_1_w = try blockTensor(&archive, l, "ln_1.weight");
        const ln_1_b = try blockTensor(&archive, l, "ln_1.bias");

        const x_ln = engine.ops.layernorm(x, ln_1_w, ln_1_b, ln_eps, ln_buf) catch |err| {
            print("layernorm failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };

        if (trace) try dumpRows("stage 1, ln_1(x)          ", x_ln, .{ -0.042636, -0.115150, -0.029298, 0.024539 });

        // stage 2: x_ln @ c_attn + bias -> (T, 3d). conv1d stores (in, out), so
        // the weight goes in as-is. no transpose, and this is gpt-2's big trap
        const c_attn_w = try blockTensor(&archive, l, "attn.c_attn.weight");
        const c_attn_b = try blockTensor(&archive, l, "attn.c_attn.bias");

        const qkv = engine.ops.matmul(x_ln, c_attn_w, qkv_buf) catch |err| {
            print("matmul failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };

        engine.ops.addBias(c_attn_b, qkv_buf) catch |err| {
            print("addBias failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };

        if (trace) try dumpRows("stage 2, c_attn -> qkv    ", qkv, .{ 0.355993, -0.143703, -0.228663, -0.914539 });

        // scores and probs are n_heads*T*T, the only buffers that grow as T^2.
        // 432 bytes at T=3, 50 MB a block at T=1024. that is why flash exists
        // stages 5 and 6: q.k/sqrt(hd) for every (head, asker, askee), masked
        const scores = try engine.ops.scores(qkv, n_heads, score_buf);
        // stage 7: each asker's row becomes a distribution over the askees
        const probs = try engine.ops.softmax(scores, probs_buf);
        // stage 8: the weighted sum over v. the heads merge by where they write
        const attent_out = try engine.ops.attnOut(probs, qkv, attent_out_buf);

        // stages 5 to 8 print as one gated block: two of them are rank 3, so
        // row() does not reach them and the loops have to be written out
        if (trace) {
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

        // stage 9: attn.c_proj, (d, d). the only op in attention where one head's
        // output can reach another head's columns. no block structure in it
        const c_proj_w = try blockTensor(&archive, l, "attn.c_proj.weight");
        const c_proj_b = try blockTensor(&archive, l, "attn.c_proj.bias");
        const atten_proj = engine.ops.matmul(attent_out, c_proj_w, atten_proj_buf) catch |err| {
            print("matmul failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
        engine.ops.addBias(c_proj_b, atten_proj_buf) catch |err| {
            print("addBias failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };

        if (trace) try dumpRows("stage 9, attn.c_proj      ", atten_proj, .{ -0.417436, -0.311160, 0.790936, 0.014430 });

        // stage 10: the first residual, in place, so x_buf stops holding stage 0
        const x_attn = engine.ops.addInto(atten_proj, x_buf) catch |err| {
            print("addInto failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
        if (trace) try dumpRows("stage 10, x + attn        ", x_attn, .{ -0.487475, -0.606738, 0.869694, 0.066274 });

        // stage 11: ln_2, the mlp branch's own copy. pre-ln, so it reads the
        // stream and never writes it, which is what keeps 12 blocks trainable
        const ln_2_w = try blockTensor(&archive, l, "ln_2.weight");
        const ln_2_b = try blockTensor(&archive, l, "ln_2.bias");
        const x_ln2 = engine.ops.layernorm(x_attn, ln_2_w, ln_2_b, ln_eps, ln_2_buf) catch |err| {
            print("layernorm failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
        if (trace) try dumpRows("stage 11, ln_2(x)         ", x_ln2, .{ -0.019011, -0.089589, 0.176246, 0.092618 });

        // stage 12: mlp.c_fc widens d to 4d. the 3072 comes off the weight
        const c_fc_w = try blockTensor(&archive, l, "mlp.c_fc.weight");
        const c_fc_b = try blockTensor(&archive, l, "mlp.c_fc.bias");
        const x_fc = engine.ops.matmul(x_ln2, c_fc_w, fc_buf) catch |err| {
            print("matmul failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
        engine.ops.addBias(c_fc_b, fc_buf) catch |err| {
            print("addBias failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
        if (trace) try dumpRows("stage 12, c_fc 768->3072  ", x_fc, .{ 0.103917, -2.684440, -3.143158, -2.129766 });

        // stage 13: gelu, elementwise, so the op never looks at the shape
        const x_gelu = engine.ops.gelu(x_fc, gelu_buf) catch |err| {
            print("gelu failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
        if (trace) try dumpRows("stage 13, gelu            ", x_gelu, .{ 0.056259, -0.009278, -0.002272, -0.035135 });

        // stage 14: mlp.c_proj narrows 4d back to d, residual width again
        const mlp_proj_w = try blockTensor(&archive, l, "mlp.c_proj.weight");
        const mlp_proj_b = try blockTensor(&archive, l, "mlp.c_proj.bias");
        const x_mlp = engine.ops.matmul(x_gelu, mlp_proj_w, mlp_proj_buf) catch |err| {
            print("matmul failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
        engine.ops.addBias(mlp_proj_b, mlp_proj_buf) catch |err| {
            print("addBias failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
        if (trace) try dumpRows("stage 14, c_proj 3072->768 ", x_mlp, .{ -0.069524, -0.336762, -0.563875, 0.407331 });

        // stage 15: the second residual, and the end of block 0. eleven more
        // blocks read this and do the same thing to it
        const x_out = engine.ops.addInto(x_mlp, x_buf) catch |err| {
            print("addInto failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
        // one line per block, checked against ref/trace_output.txt's tail
        var lbl: [40]u8 = undefined;
        const want = if (l < after_block.len) after_block[l] else [4]f64{ 0, 0, 0, 0 };
        try dumpRows(try std.fmt.bufPrint(&lbl, "after block {d:2}          ", .{l}), x_out, want);
    }

    const ln_f_w = try archive.tensor("ln_f.weight");
    const ln_f_b = try archive.tensor("ln_f.bias");

    const ln_f_buf = try arena.alloc(f32, T * d);
    const x_final = engine.ops.layernorm(x, ln_f_w, ln_f_b, ln_eps, ln_f_buf) catch |err| {
        print("layernorm failed: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };

    const logits_buf = try arena.alloc(f32, T * wte.shape[0]);
    const logits = engine.ops.matmulT(x_final, wte, logits_buf) catch |err| {
        print("matmulT failed: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };

    // stage 16: the only layernorm on the stream itself, after 24 additions
    try dumpRows("16. ln_f(x)              ", x_final, .{ -0.111646, -0.037578, -0.262461, 0.008913 });
    // stage 17: wte does double duty, so a logit is a dot with a token's own row
    try dumpRows("17. logits = x @ wte^T   ", logits, .{ -33.102116, -31.863813, -35.059978, -34.732552 });

    // row 0 answers "after the". the prediction is the last row.
    // the answer key is for one prompt, so only check against it for that one
    const is_trace_prompt = T == 3 and ids[0] == 1169 and ids[1] == 3797 and ids[2] == 3332;
    try dumpTop5("top 5 after the prompt", try logits.row(T - 1), is_trace_prompt);
}
const Tensor = engine.tensors.Tensor;

// ref/trace_output.txt, the "after block N" tail: row 0's first four values.
// twelve entries, so pointing this binary at a deeper model prints zeros here
// rather than reading past the end.
const after_block = [_][4]f64{
    .{ -0.556998, -0.943499, 0.305819, 0.473605 },
    .{ -0.703278, -1.208304, 0.580388, 0.318581 },
    .{ -0.390360, -1.387272, 0.494973, 0.339614 },
    .{ -0.365191, -1.368271, 0.572699, 0.327877 },
    .{ -0.523441, -1.446450, 0.499137, 0.256492 },
    .{ -0.520705, -1.539815, 0.552617, 0.203365 },
    .{ -0.593299, -1.532403, 0.597618, 0.113689 },
    .{ -0.661974, -1.424629, 0.464780, -0.030552 },
    .{ -0.649105, -1.367244, 0.428262, -0.104495 },
    .{ -0.733691, -1.292548, 0.176763, -0.132338 },
    .{ -0.903759, -1.099127, -0.139089, -0.138065 },
    .{ -0.571480, -0.195178, -0.890797, 0.666918 },
};
fn blockTensor(archive: *const engine.safetensors.Archive, layer: u64, suffix: []const u8) !Tensor {
    var buf: [64]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "h.{d}.{s}", .{ layer, suffix });
    return archive.tensor(name);
}

// ref/trace_output.txt's own top-5. ids, because decoding them needs a
// tokenizer, which is a later step. 319 is ' on', then ' in' ' down' ' there' ' up'
const want_top5 = [5]u64{ 319, 287, 866, 612, 510 };

/// Prints the k largest logits of one row, repeated max rather than a sort:
/// five passes over 50257 floats beats ordering all of them to look at five.
/// Scaffolding for checking stage 17; the real sampler replaces it.
fn dumpTop5(label: []const u8, row: Tensor, check: bool) !void {
    const print = std.debug.print;
    print("\n{s}\n", .{label});

    var taken: [5]u64 = @splat(std.math.maxInt(u64));
    for (0..5) |rank| {
        var best: u64 = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (0..row.shape[0]) |j| {
            if (std.mem.indexOfScalar(u64, taken[0..rank], j) != null) continue;
            if (row.data[j] > best_v) {
                best_v = row.data[j];
                best = j;
            }
        }
        taken[rank] = best;
        print("  id {d:6}   logit {d:10.4}", .{ best, best_v });
        if (check) print("   pytorch id {d:6}  {s}", .{
            want_top5[rank], if (best == want_top5[rank]) "ok" else "MISMATCH",
        });
        print("\n", .{});
    }
    print("  greedy pick -> id {d}\n", .{taken[0]});
}

/// Prints the first four values of every row next to PyTorch's row 0, which is
/// the only check that matters while the stages are unverified. Matrices only;
/// the rank 3 score blocks are printed inline with at().
fn dumpRows(label: []const u8, t: Tensor, want: [4]f64) !void {
    const print = std.debug.print;
    print("\n{s}  shape {any}\n", .{ label, t.shape[0..2] });
    for (0..t.shape[0]) |i| {
        const r = try t.row(i);
        print("  pos {d:2}               {d:12.6} {d:12.6} {d:12.6} {d:12.6}\n", .{
            i, r.at(.{0}), r.at(.{1}), r.at(.{2}), r.at(.{3}),
        });
    }
    print("  pytorch row 0        {d:12.6} {d:12.6} {d:12.6} {d:12.6}\n", .{
        want[0], want[1], want[2], want[3],
    });
}
