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

    if (args.len < 3) usage();

    const tensor_path = args[1];
    const opt = try parseArgs(arena, args);
    print("seed {d}  temperature {d:.2}  top-k {d}  top-p {d:.2}  max-new {d}\n", .{
        opt.seed, opt.temperature, opt.top_k, opt.top_p, opt.max_new,
    });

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
    var mdl = try engine.model.Model.load(arena, &archive, io, tensor_path);
    defer mdl.deinit(arena);
    print("\nwte {any}  wpe {any}  width {d}  layers {d}\n", .{
        mdl.wte.shape[0..2], mdl.wpe.shape[0..2], mdl.d, mdl.conf.n_layer,
    });

    // token ids off the command line. a tokenizer replaces parseArgs's number
    // reading later and nothing else has to change.
    const prompt_len = opt.n_prompt;
    const max_T = prompt_len + opt.max_new; // what the buffers are sized by
    var T = prompt_len; // how many tokens are real right now
    const ids = opt.ids;

    var smp = try engine.sampler.Sampler.init(
        arena,
        mdl.wte.shape[0],
        opt.seed,
        opt.temperature,
        opt.top_k,
        opt.top_p,
    );
    defer smp.deinit(arena);

    // one wave of activations, sized by max_T once and sliced to T each step
    var st = try engine.model.State.init(arena, &mdl, max_T);
    defer st.deinit(arena);

    const d = mdl.d;
    const n_heads = mdl.conf.n_head;
    const ln_eps = mdl.conf.layer_norm_epsilon;
    const stop_token_id = mdl.conf.eos_token_id;
    const blocks = mdl.blocks;
    const qkv_cols = mdl.qkv_cols;
    const hidden = mdl.hidden;

    //generation loop
    while (T < max_T) : (T += 1) {
        // the only place that knows T. every stage below reads these names, so
        // none of them has to care. this block moves inside the generation loop
        const x_buf = st.x_pool[0 .. T * d];
        const ln_buf = st.ln_pool[0 .. T * d];
        const qkv_buf = st.qkv_pool[0 .. T * qkv_cols];
        const score_buf = st.score_pool[0 .. n_heads * T * T];
        const probs_buf = st.probs_pool[0 .. n_heads * T * T];
        const attent_out_buf = st.attent_out_pool[0 .. T * d];
        const atten_proj_buf = st.atten_proj_pool[0 .. T * d];
        const ln_2_buf = st.ln_2_pool[0 .. T * d];
        const fc_buf = st.fc_pool[0 .. T * hidden];
        const gelu_buf = st.gelu_pool[0 .. T * hidden];
        const mlp_proj_buf = st.mlp_proj_pool[0 .. T * d];
        const x = engine.ops.embed(mdl.wte, mdl.wpe, ids[0..T], x_buf) catch |err| {
            print("embed failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };

        // the twelve blocks. identical shapes, their own weights, one buffer set
        // between them: x_buf is the only thing that crosses a block boundary.
        for (0..mdl.conf.n_layer) |l| {
            // stage 1: ln_1(x), each row to mean 0 variance 1 then gamma and beta.
            // eps is a caller's argument so ops.zig never learns a gpt-2 number
            const ln_1_w = blocks[l].ln_1_w;
            const ln_1_b = blocks[l].ln_1_b;

            const x_ln = engine.ops.layernorm(x, ln_1_w, ln_1_b, ln_eps, ln_buf) catch |err| {
                print("layernorm failed: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };

            // stage 2: x_ln @ c_attn + bias -> (T, 3d). conv1d stores (in, out), so
            // the weight goes in as-is. no transpose, and this is gpt-2's big trap
            const c_attn_w = blocks[l].attn_w;
            const c_attn_b = blocks[l].attn_b;

            const qkv = engine.ops.matmul(x_ln, c_attn_w, qkv_buf) catch |err| {
                print("matmul failed: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };

            engine.ops.addBias(c_attn_b, qkv_buf) catch |err| {
                print("addBias failed: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };

            // scores and probs are n_heads*T*T, the only buffers that grow as T^2.
            // 432 bytes at T=3, 50 MB a block at T=1024. that is why flash exists
            // stages 5 and 6: q.k/sqrt(hd) for every (head, asker, askee), masked
            const scores = try engine.ops.scores(qkv, n_heads, score_buf);
            // stage 7: each asker's row becomes a distribution over the askees
            const probs = try engine.ops.softmax(scores, probs_buf);
            // stage 8: the weighted sum over v. the heads merge by where they write
            const attent_out = try engine.ops.attnOut(probs, qkv, attent_out_buf);

            // stage 9: attn.c_proj, (d, d). the only op in attention where one head's
            // output can reach another head's columns. no block structure in it
            const c_proj_w = blocks[l].attn_proj_w;
            const c_proj_b = blocks[l].attn_proj_b;
            const atten_proj = engine.ops.matmul(attent_out, c_proj_w, atten_proj_buf) catch |err| {
                print("matmul failed: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };
            engine.ops.addBias(c_proj_b, atten_proj_buf) catch |err| {
                print("addBias failed: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };

            // stage 10: the first residual, in place, so x_buf stops holding stage 0
            const x_attn = engine.ops.addInto(atten_proj, x_buf) catch |err| {
                print("addInto failed: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };

            // stage 11: ln_2, the mlp branch's own copy. pre-ln, so it reads the
            // stream and never writes it, which is what keeps 12 blocks trainable
            const ln_2_w = blocks[l].ln_2_w;
            const ln_2_b = blocks[l].ln_2_b;
            const x_ln2 = engine.ops.layernorm(x_attn, ln_2_w, ln_2_b, ln_eps, ln_2_buf) catch |err| {
                print("layernorm failed: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };

            // stage 12: mlp.c_fc widens d to 4d. the 3072 comes off the weight
            const c_fc_w = blocks[l].fc_w;
            const c_fc_b = blocks[l].fc_b;
            const x_fc = engine.ops.matmul(x_ln2, c_fc_w, fc_buf) catch |err| {
                print("matmul failed: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };
            engine.ops.addBias(c_fc_b, fc_buf) catch |err| {
                print("addBias failed: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };

            // stage 13: gelu, elementwise, so the op never looks at the shape
            const x_gelu = engine.ops.gelu(x_fc, gelu_buf) catch |err| {
                print("gelu failed: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };

            // stage 14: mlp.c_proj narrows 4d back to d, residual width again
            const mlp_proj_w = blocks[l].mlp_proj_w;
            const mlp_proj_b = blocks[l].mlp_proj_b;
            const x_mlp = engine.ops.matmul(x_gelu, mlp_proj_w, mlp_proj_buf) catch |err| {
                print("matmul failed: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };
            engine.ops.addBias(mlp_proj_b, mlp_proj_buf) catch |err| {
                print("addBias failed: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };

            // stage 15: the second residual, and the end of block 0. eleven more
            // blocks read this and do the same thing to it
            // the result is x_buf itself, which the next block reads as x
            _ = engine.ops.addInto(x_mlp, x_buf) catch |err| {
                print("addInto failed: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };
        }

                
        const ln_f_buf = st.ln_f_pool[0 .. T * d];
        const x_final = engine.ops.layernorm(x, mdl.ln_f_w, mdl.ln_f_b, ln_eps, ln_f_buf) catch |err| {
            print("layernorm failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };

        // only the last row predicts anything. rows 0..T-2 answer "what follows
        // token 5", which ids already knows. they exist because the forward
        // pass is shaped for training, where all T rows are a training signal.
        // a (1,d) view, no copy, and it turns 22.9 GMAC of unembedding into 1.2
        const last = try Tensor.init(x_final.data[(T - 1) * d ..][0..d], &.{ 1, d });

        const logits_buf = st.logits_pool[0..mdl.wte.shape[0]];
        const logits = engine.ops.matmulT(last, mdl.wte, logits_buf) catch |err| {
            print("matmulT failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
        // row 0 because there is only one row, now and forever
        const next = try smp.sample(try logits.row(0));

        if (next == stop_token_id) break;
        print("\nnext token -> {d}\n", .{next});
        ids[T] = next;
    }
}
const Tensor = engine.tensors.Tensor;

// defaults are roughly the common api ones. temperature 0 is greedy and
// reproduces ref/greedy.py exactly; top-k 0 and top-p 1 each turn that cut off
const Opts = struct {
    temperature: f32 = 1.0,
    top_k: usize = 40,
    top_p: f32 = 0.95,
    seed: u64 = 42,
    max_new: usize = 32,
    ids: []u64 = &.{}, // the prompt, then room for max_new more
    n_prompt: usize = 0,
};

fn usage() noreturn {
    const print = std.debug.print;
    print("usage: engine <model.safetensors> [options] <token id> [token id ...]\n\n", .{});
    print("  --temp F      sampling temperature, 0 is greedy     (default 1.0)\n", .{});
    print("  --top-k N     keep the N most likely, 0 is off      (default 40)\n", .{});
    print("  --top-p F     keep the smallest set summing to F    (default 0.95)\n", .{});
    print("  --seed N      rng seed, so a run can be repeated    (default 42)\n", .{});
    print("  --max-new N   how many tokens to generate           (default 32)\n\n", .{});
    print("  engine $PIX_WEIGHTS --temp 0 1169 3797 3332    (\"the cat sat\", greedy)\n", .{});
    std.process.exit(1);
}

// two passes: the first reads the flags and counts the bare numbers, because
// the ids buffer is sized by n_prompt + max_new and max_new is itself a flag.
fn parseArgs(gpa: std.mem.Allocator, args: []const [:0]const u8) !Opts {
    const print = std.debug.print;
    var o = Opts{};

    var i: usize = 2;
    while (i < args.len) {
        const a = args[i];
        if (!std.mem.startsWith(u8, a, "--")) {
            o.n_prompt += 1;
            i += 1;
            continue;
        }
        if (i + 1 >= args.len) {
            print("{s} needs a value\n\n", .{a});
            usage();
        }
        const v = args[i + 1];
        if (std.mem.eql(u8, a, "--temp")) {
            o.temperature = std.fmt.parseFloat(f32, v) catch usage();
        } else if (std.mem.eql(u8, a, "--top-k")) {
            o.top_k = std.fmt.parseInt(usize, v, 10) catch usage();
        } else if (std.mem.eql(u8, a, "--top-p")) {
            o.top_p = std.fmt.parseFloat(f32, v) catch usage();
        } else if (std.mem.eql(u8, a, "--seed")) {
            o.seed = std.fmt.parseInt(u64, v, 10) catch usage();
        } else if (std.mem.eql(u8, a, "--max-new")) {
            o.max_new = std.fmt.parseInt(usize, v, 10) catch usage();
        } else {
            print("unknown option {s}\n\n", .{a});
            usage();
        }
        i += 2;
    }

    if (o.n_prompt == 0) {
        print("no token ids given\n\n", .{});
        usage();
    }
    if (o.max_new == 0) {
        print("--max-new must be at least 1\n\n", .{});
        usage();
    }

    o.ids = try gpa.alloc(u64, o.n_prompt + o.max_new);
    var n: usize = 0;
    i = 2;
    while (i < args.len) {
        if (std.mem.startsWith(u8, args[i], "--")) {
            i += 2;
            continue;
        }
        o.ids[n] = std.fmt.parseInt(u64, args[i], 10) catch |err| {
            print("{s} is not a token id: {s}\n\n", .{ args[i], @errorName(err) });
            usage();
        };
        n += 1;
        i += 1;
    }
    return o;
}
