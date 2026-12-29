//! gpt-2 as data: Block holds one layer's twelve tensors, Model the whole
//! stack, State the activations and the kv cache. Model is const and shared,
//! State is per sequence, which is what lets two of them share one mapping.

const std = @import("std");
const tensors = @import("tensors.zig");
const Tensor = tensors.Tensor;
const safetensors = @import("safetensors.zig");
const config = @import("config.zig");
const ops = @import("ops.zig");
const prof = @import("prof.zig");
const Pool = @import("pool.zig").Pool;
const quant = @import("quant.zig");
const QTensor = quant.Tensor;

pub const Block = struct {
    ln_1_w: Tensor,
    ln_1_b: Tensor,
    attn_w: Tensor, // c_attn, 768 -> 2304
    attn_b: Tensor,
    attn_proj_w: Tensor, // attn.c_proj, 768 -> 768
    attn_proj_b: Tensor,
    ln_2_w: Tensor,
    ln_2_b: Tensor,
    fc_w: Tensor, // mlp.c_fc, 768 -> 3072
    fc_b: Tensor,
    mlp_proj_w: Tensor, // mlp.c_proj, 3072 -> 768
    mlp_proj_b: Tensor,

    // twelve hash lookups once, instead of twelve per block per token
    pub fn load(archive: *const safetensors.Archive, layer: u64) !Block {
        return .{
            .ln_1_w = try one(archive, layer, "ln_1.weight"),
            .ln_1_b = try one(archive, layer, "ln_1.bias"),
            .attn_w = try one(archive, layer, "attn.c_attn.weight"),
            .attn_b = try one(archive, layer, "attn.c_attn.bias"),
            .attn_proj_w = try one(archive, layer, "attn.c_proj.weight"),
            .attn_proj_b = try one(archive, layer, "attn.c_proj.bias"),
            .ln_2_w = try one(archive, layer, "ln_2.weight"),
            .ln_2_b = try one(archive, layer, "ln_2.bias"),
            .fc_w = try one(archive, layer, "mlp.c_fc.weight"),
            .fc_b = try one(archive, layer, "mlp.c_fc.bias"),
            .mlp_proj_w = try one(archive, layer, "mlp.c_proj.weight"),
            .mlp_proj_b = try one(archive, layer, "mlp.c_proj.bias"),
        };
    }
};

pub const QBlock = struct { attn_w: QTensor, attn_proj_w: QTensor, fc_w: QTensor, mlp_proj_w: QTensor };

fn one(archive: *const safetensors.Archive, layer: u64, suffix: []const u8) !Tensor {
    var buf: [64]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "h.{d}.{s}", .{ layer, suffix });
    return archive.tensor(name);
}

// one per layer, resolved before the generation loop. a Tensor owns nothing,
// so this is 12 x 12 views into the mapping, under 7 KB
pub fn loadBlocks(gpa: std.mem.Allocator, archive: *const safetensors.Archive, n_layer: u64) ![]Block {
    const blocks = try gpa.alloc(Block, n_layer);
    for (blocks, 0..) |*b, l| b.* = try Block.load(archive, l);
    return blocks;
}

pub const Model = struct {
    conf: config.Config,
    wte: Tensor,
    wpe: Tensor,
    ln_f_w: Tensor,
    ln_f_b: Tensor,
    blocks: []Block,
    d: u64, // wte.shape[1]
    qkv_cols: u64, // blocks[0].attn_w.shape[1]
    hidden: u64, // blocks[0].fc_w.shape[1]
    q: ?QModel = null,

    pub fn load(gpa: std.mem.Allocator, archive: *const safetensors.Archive, io: std.Io, path: []const u8) !Model {
        const qkv_cols = (try archive.tensor("h.0.attn.c_attn.weight")).shape[1]; // 3d
        const hidden = (try archive.tensor("h.0.mlp.c_fc.weight")).shape[1]; // 4d
        const wte = try archive.tensor("wte.weight");
        const wpe = try archive.tensor("wpe.weight");
        const d = wte.shape[1];
        const conf = try config.load(gpa, io, path);
        const blocks = try loadBlocks(gpa, archive, conf.n_layer);
        const ln_f_w = try archive.tensor("ln_f.weight");
        const ln_f_b = try archive.tensor("ln_f.bias");

        return .{
            .conf = conf,
            .wte = wte,
            .wpe = wpe,
            .ln_f_w = ln_f_w,
            .ln_f_b = ln_f_b,
            .blocks = blocks,
            .d = d,
            .qkv_cols = qkv_cols,
            .hidden = hidden,
        };
    }

    pub fn quantize(self: *Model, gpa: std.mem.Allocator) !void {
        //wte + the 4 tensors we want to quantize
        const n_layer = self.conf.n_layer;

        const q_blocks = try gpa.alloc(QBlock, n_layer);
        // null again on failure, so deinit never reaches the undefined slab below
        errdefer {
            gpa.free(q_blocks);
            self.q = null;
        }
        self.q = .{ .blocks = q_blocks, .wte = undefined, .slab = undefined };

        const list = try gpa.alloc(Tensor, 1 + n_layer * 4);
        defer gpa.free(list);
        const dst = try gpa.alloc(*QTensor, 1 + n_layer * 4);
        defer gpa.free(dst);

        list[0] = self.wte;
        dst[0] = &self.q.?.wte;
        var at: usize = 1;
        for (0..n_layer) |l| {
            list[at] = self.blocks[l].attn_w;
            dst[at] = &self.q.?.blocks[l].attn_w;
            at += 1;
            list[at] = self.blocks[l].attn_proj_w;
            dst[at] = &self.q.?.blocks[l].attn_proj_w;
            at += 1;
            list[at] = self.blocks[l].fc_w;
            dst[at] = &self.q.?.blocks[l].fc_w;
            at += 1;
            list[at] = self.blocks[l].mlp_proj_w;
            dst[at] = &self.q.?.blocks[l].mlp_proj_w;
            at += 1;
        }
        std.debug.assert(at == list.len);
        var n: u64 = 0;
        for (list) |tensor| {
            std.debug.assert(tensor.shape[1] % 32 == 0);
            n += tensor.shape[1] * tensor.shape[0];
        }
        //quant window + scale window(*2 for f16 bytes)
        const slab = try gpa.alignedAlloc(u8, .@"64", n + n / 32 * 2);
        errdefer gpa.free(slab);
        self.q.?.slab = slab;

        var qc: u64 = 0;
        var sc = n;
        var maxi: u64 = 0;
        for (list) |tensor| maxi = @max(maxi, tensor.shape[1] * tensor.shape[0]);
        const tmp = try gpa.alloc(f32, maxi);
        defer gpa.free(tmp);
        for (0..list.len) |i| {
            const k = list[i].shape[0] * list[i].shape[1];
            const qwindow = std.mem.bytesAsSlice(i8, slab[qc..][0..k]);
            const swindow = std.mem.bytesAsSlice(f16, slab[sc..][0 .. k / 32 * 2]);
            var shape = list[i].shape;

            if (i == 0) {
                try quant.quantizeQ8(list[i].data, qwindow, swindow);
            } else {
                const K = list[i].shape[0];
                const N = list[i].shape[1];
                for (0..N) |j| {
                    for (0..K) |kk| {
                        tmp[j * K + kk] = list[i].data[kk * N + j];
                    }
                }
                try quant.quantizeQ8(tmp[0..k], qwindow, swindow);
                shape = .{ N, K, 1, 1 };
            }
            dst[i].* = .{ .q = qwindow, .scales = swindow, .shape = shape };
            qc += k;
            sc += k / 32 * 2;
        }
    }

    pub fn deinit(self: *Model, gpa: std.mem.Allocator) void {
        if (self.q) |*qm| qm.deinit(gpa);
        gpa.free(self.blocks);
    }

    // n_q new tokens starting at position pos, the last row of logits out.
    // pos == 0 is prefill, pos > 0 reads the cache for everything before it
    pub fn forward(self: *const Model, st: *State, ids: []const u64, pos: u64, pool: ?*Pool) !Tensor {
        const n_q = ids.len; // how many are new
        const n_kv = pos + n_q; // how many exist after this call
        // the pools never resize, these windows do
        const x_buf = st.x_pool[0 .. n_q * self.d];
        const ln_buf = st.ln_pool[0 .. n_q * self.d];
        const qkv_buf = st.qkv_pool[0 .. n_q * self.qkv_cols];
        const q_buf = st.q_pool[0 .. n_q * self.d];

        // the only two that need both counts
        const score_buf = st.score_pool[0 .. self.conf.n_head * n_q * n_kv];
        const probs_buf = st.probs_pool[0 .. self.conf.n_head * n_q * n_kv];
        const attent_out_buf = st.attent_out_pool[0 .. n_q * self.d];
        const atten_proj_buf = st.atten_proj_pool[0 .. n_q * self.d];
        const ln_2_buf = st.ln_2_pool[0 .. n_q * self.d];
        const fc_buf = st.fc_pool[0 .. n_q * self.hidden];
        const gelu_buf = st.gelu_pool[0 .. n_q * self.hidden];
        const mlp_proj_buf = st.mlp_proj_pool[0 .. n_q * self.d];
        var lap = prof.begin();
        const x = try ops.embed(self.wte, self.wpe, ids, pos, x_buf);
        lap.mark(.embed);

        // decode only: the k-split needs M == 1, so prefill keeps the f32 path
        const qm: ?QModel = if (n_q == 1) self.q else null;

        // identical shapes, own weights. x_buf is all that crosses a block
        for (0..self.conf.n_layer) |l| {
            // stage 1: ln_1. eps comes from the caller
            const ln_1_w = self.blocks[l].ln_1_w;
            const ln_1_b = self.blocks[l].ln_1_b;

            const x_ln = try ops.layernorm(x, ln_1_w, ln_1_b, self.conf.layer_norm_epsilon, ln_buf);
            lap.mark(.ln_1);

            // stage 2: c_attn -> (T, 3d). conv1d stores (in, out), so no transpose
            const c_attn_w = self.blocks[l].attn_w;
            const c_attn_b = self.blocks[l].attn_b;

            if (qm) |m|
                _ = try ops.matmulQ8TPool(x_ln, m.blocks[l].attn_w, qkv_buf, pool)
            else
                _ = try ops.matmulPool(x_ln, c_attn_w, qkv_buf, pool);
            lap.mark(.qkv);
            _ = try ops.addBias(c_attn_b, qkv_buf);
            lap.mark(.qkv_bias);

            // split the row three ways. after addBias, or q loses its bias.
            // k and v land in the cache, q is scratch for this layer only
            const layer_base = l * st.max_T * self.d;
            for (0..n_q) |t| {
                const src = t * self.qkv_cols;
                const dst_q = t * self.d;
                const dst_kv = layer_base + (pos + t) * self.d;
                @memcpy(q_buf[dst_q .. dst_q + self.d], qkv_buf[src .. src + self.d]);
                @memcpy(st.k_pool[dst_kv .. dst_kv + self.d], qkv_buf[src + self.d .. src + 2 * self.d]);
                @memcpy(st.v_pool[dst_kv .. dst_kv + self.d], qkv_buf[src + 2 * self.d .. src + 3 * self.d]);
            }

            lap.mark(.split);
            const q = try Tensor.init(q_buf[0 .. n_q * self.d], &.{ n_q, self.d });
            // q is only the new rows, k and v are all of them. that is the cache
            const k = try Tensor.init(st.k_pool[layer_base..][0 .. n_kv * self.d], &.{ n_kv, self.d });
            const v = try Tensor.init(st.v_pool[layer_base..][0 .. n_kv * self.d], &.{ n_kv, self.d });

            // the only buffers that grow as T^2: 50 MB a block at T=1024
            // stages 5 to 8. decode is one asker, so the three fuse into one
            // dispatch split by head; prefill keeps the three separate kernels
            const attent_out = if (n_q == 1) blk: {
                const out = try ops.attentionPool(q, k, v, self.conf.n_head, score_buf, attent_out_buf, pool);
                lap.mark(.attention);
                break :blk out;
            } else blk: {
                // stages 5 and 6: q.k/sqrt(hd) per (head, asker, askee), masked
                const scores = try ops.scores(q, k, self.conf.n_head, score_buf);
                lap.mark(.scores);
                // stage 7: each asker's row becomes a distribution
                const probs = try ops.softmax(scores, probs_buf);
                lap.mark(.softmax);
                // stage 8: the weighted sum over v. heads merge by where they write
                const out = try ops.attnOut(probs, v, attent_out_buf);
                lap.mark(.attn_out);
                break :blk out;
            };

            // stage 9: attn.c_proj. where one head reaches another head's columns
            const c_proj_w = self.blocks[l].attn_proj_w;
            const c_proj_b = self.blocks[l].attn_proj_b;
            const atten_proj = if (qm) |m|
                try ops.matmulQ8TPool(attent_out, m.blocks[l].attn_proj_w, atten_proj_buf, pool)
            else
                try ops.matmulPool(attent_out, c_proj_w, atten_proj_buf, pool);
            lap.mark(.attn_proj);
            _ = try ops.addBias(c_proj_b, atten_proj_buf);
            lap.mark(.attn_proj_bias);

            // stage 10: the first residual, in place
            const x_attn = try ops.addInto(atten_proj, x_buf);
            lap.mark(.resid_1);

            // stage 11: ln_2. pre-ln reads the stream and never writes it
            const ln_2_w = self.blocks[l].ln_2_w;
            const ln_2_b = self.blocks[l].ln_2_b;
            const x_ln2 = try ops.layernorm(x_attn, ln_2_w, ln_2_b, self.conf.layer_norm_epsilon, ln_2_buf);
            lap.mark(.ln_2);

            // stage 12: c_fc widens d to 4d
            const c_fc_w = self.blocks[l].fc_w;
            const c_fc_b = self.blocks[l].fc_b;
            const x_fc = if (qm) |m|
                try ops.matmulQ8TPool(x_ln2, m.blocks[l].fc_w, fc_buf, pool)
            else
                try ops.matmulPool(x_ln2, c_fc_w, fc_buf, pool);
            lap.mark(.fc);
            _ = try ops.addBias(c_fc_b, fc_buf);
            lap.mark(.fc_bias);

            // stage 13: gelu, elementwise
            const x_gelu = try ops.gelu(x_fc, gelu_buf);
            lap.mark(.gelu);

            // stage 14: c_proj narrows 4d back to d
            const mlp_proj_w = self.blocks[l].mlp_proj_w;
            const mlp_proj_b = self.blocks[l].mlp_proj_b;
            const x_mlp = if (qm) |m|
                try ops.matmulQ8TPool(x_gelu, m.blocks[l].mlp_proj_w, mlp_proj_buf, pool)
            else
                try ops.matmulPool(x_gelu, mlp_proj_w, mlp_proj_buf, pool);
            lap.mark(.mlp_proj);
            _ = try ops.addBias(mlp_proj_b, mlp_proj_buf);
            lap.mark(.mlp_proj_bias);

            // stage 15: the second residual. the result is x_buf
            _ = try ops.addInto(x_mlp, x_buf);
            lap.mark(.resid_2);
        }

        // stage 16: the only layernorm on the stream itself
        const ln_f_buf = st.ln_f_pool[0 .. n_q * self.d];
        const x_final = try ops.layernorm(x, self.ln_f_w, self.ln_f_b, self.conf.layer_norm_epsilon, ln_f_buf);
        lap.mark(.ln_f);

        // only the last row predicts. a (1,d) view, no copy
        const last = try Tensor.init(x_final.data[(n_q - 1) * self.d ..][0..self.d], &.{ 1, self.d });

        const logits_buf = st.logits_pool[0..self.wte.shape[0]];
        // stage 17: wte does double duty, there is no lm_head
        const logits = if (qm) |m|
            try ops.matmulQ8TPool(last, m.wte, logits_buf, pool)
        else
            try ops.matmulTPool(last, self.wte, logits_buf, pool);
        lap.mark(.logits);
        // row 0 because there is only one row, now and forever
        return logits.row(0);
    }
};

pub const QModel = struct {
    blocks: []QBlock,
    wte: QTensor,
    slab: []align(64) u8, // every QTensor above is a window into this, not its own alloc

    pub fn deinit(self: *QModel, gpa: std.mem.Allocator) void {
        gpa.free(self.slab);
        gpa.free(self.blocks);
    }
};

// the mutable half: one wave of activations, plus the kv cache. sized by max_T once, then sliced
pub const State = struct {
    max_T: u64, // the cache stride is l * max_T * d, so State has to know it
    // empty by default, so a State that failed halfway through init is freeable
    x_pool: []f32 = &.{},
    ln_pool: []f32 = &.{},
    qkv_pool: []f32 = &.{},
    q_pool: []f32 = &.{}, // scratch, only the new rows
    k_pool: []f32 = &.{}, // the cache: n_layers * max_T * d
    v_pool: []f32 = &.{},
    score_pool: []f32 = &.{},
    probs_pool: []f32 = &.{},
    attent_out_pool: []f32 = &.{},
    atten_proj_pool: []f32 = &.{},
    ln_2_pool: []f32 = &.{},
    fc_pool: []f32 = &.{},
    gelu_pool: []f32 = &.{},
    mlp_proj_pool: []f32 = &.{},
    ln_f_pool: []f32 = &.{},
    logits_pool: []f32 = &.{},

    pub fn init(gpa: std.mem.Allocator, m: *const Model, max_T: u64) !State {
        const d = m.d;
        const scores = m.conf.n_head * max_T * max_T; // the T^2 one
        var st: State = .{ .max_T = max_T };
        errdefer st.deinit(gpa);
        st.x_pool = try gpa.alloc(f32, max_T * d);
        st.ln_pool = try gpa.alloc(f32, max_T * d);
        st.qkv_pool = try gpa.alloc(f32, max_T * m.qkv_cols);
        st.q_pool = try gpa.alloc(f32, max_T * d);
        st.k_pool = try gpa.alloc(f32, m.conf.n_layer * max_T * d);
        st.v_pool = try gpa.alloc(f32, m.conf.n_layer * max_T * d);
        st.score_pool = try gpa.alloc(f32, scores);
        st.probs_pool = try gpa.alloc(f32, scores);
        st.attent_out_pool = try gpa.alloc(f32, max_T * d);
        st.atten_proj_pool = try gpa.alloc(f32, max_T * d);
        st.ln_2_pool = try gpa.alloc(f32, max_T * d);
        st.fc_pool = try gpa.alloc(f32, max_T * m.hidden);
        st.gelu_pool = try gpa.alloc(f32, max_T * m.hidden);
        st.mlp_proj_pool = try gpa.alloc(f32, max_T * d);
        st.ln_f_pool = try gpa.alloc(f32, max_T * d);
        // just the last row, so no max_T in it
        st.logits_pool = try gpa.alloc(f32, m.wte.shape[0]);
        return st;
    }

    // in init's order, so a field added to one and not the other shows up as a gap
    pub fn deinit(self: *State, gpa: std.mem.Allocator) void {
        gpa.free(self.x_pool);
        gpa.free(self.ln_pool);
        gpa.free(self.qkv_pool);
        gpa.free(self.q_pool);
        gpa.free(self.k_pool);
        gpa.free(self.v_pool);
        gpa.free(self.score_pool);
        gpa.free(self.probs_pool);
        gpa.free(self.attent_out_pool);
        gpa.free(self.atten_proj_pool);
        gpa.free(self.ln_2_pool);
        gpa.free(self.fc_pool);
        gpa.free(self.gelu_pool);
        gpa.free(self.mlp_proj_pool);
        gpa.free(self.ln_f_pool);
        gpa.free(self.logits_pool);
    }
};

// a Model with only the fields State.init reads, so the pools can be tested
// without a weights file
fn tinyModel(wte_buf: []f32) Model {
    return .{
        .conf = .{
            .n_head = 2,
            .n_layer = 3,
            .n_embd = 4,
            .n_ctx = 8,
            .vocab_size = 5,
            .layer_norm_epsilon = 1e-5,
            .eos_token_id = 0,
        },
        .wte = Tensor.init(wte_buf, &.{ 5, 4 }) catch unreachable,
        .wpe = Tensor.init(wte_buf, &.{ 5, 4 }) catch unreachable,
        .ln_f_w = Tensor.init(wte_buf[0..4], &.{4}) catch unreachable,
        .ln_f_b = Tensor.init(wte_buf[0..4], &.{4}) catch unreachable,
        .blocks = &.{},
        .d = 4,
        .qkv_cols = 12,
        .hidden = 16,
    };
}

test "State: init then deinit frees every pool" {
    // testing.allocator fails the test on a leak, which is the whole assertion.
    // before q_pool, k_pool and v_pool were added to deinit this leaked 3 of 16
    var wte_buf: [20]f32 = @splat(0);
    const m = tinyModel(&wte_buf);
    var st = try State.init(std.testing.allocator, &m, 8);
    st.deinit(std.testing.allocator);
}

test "State: a failed allocation frees what it already took" {
    var wte_buf: [20]f32 = @splat(0);
    const m = tinyModel(&wte_buf);
    // 16 pools, so every prefix of the sequence gets to be the one that fails
    for (0..16) |i| {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = i });
        try std.testing.expectError(error.OutOfMemory, State.init(fa.allocator(), &m, 8));
        try std.testing.expectEqual(fa.allocations, fa.deallocations);
    }
}

test "QModel: deinit frees the slab and the blocks" {
    const gpa = std.testing.allocator;
    var qm = QModel{
        .blocks = try gpa.alloc(QBlock, 3),
        .wte = undefined,
        .slab = try gpa.alignedAlloc(u8, .@"64", 64),
    };
    qm.deinit(gpa);
}
