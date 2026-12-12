const std = @import("std");
const tensors = @import("tensors.zig");
const Tensor = tensors.Tensor;
const safetensors = @import("safetensors.zig");
const config = @import("config.zig");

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

    pub fn deinit(self: *Model, gpa: std.mem.Allocator) void {
        gpa.free(self.blocks);
    }
};

// the mutable half: one wave of activations. sized by max_T once, then sliced
// to T each step. a second sequence means a second State, not a second Model
pub const State = struct {
    x_pool: []f32,
    ln_pool: []f32,
    qkv_pool: []f32,
    score_pool: []f32,
    probs_pool: []f32,
    attent_out_pool: []f32,
    atten_proj_pool: []f32,
    ln_2_pool: []f32,
    fc_pool: []f32,
    gelu_pool: []f32,
    mlp_proj_pool: []f32,
    ln_f_pool: []f32,
    logits_pool: []f32,

    pub fn init(gpa: std.mem.Allocator, m: *const Model, max_T: u64) !State {
        const d = m.d;
        const scores = m.conf.n_head * max_T * max_T; // the T^2 one
        return .{
            .x_pool = try gpa.alloc(f32, max_T * d),
            .ln_pool = try gpa.alloc(f32, max_T * d),
            .qkv_pool = try gpa.alloc(f32, max_T * m.qkv_cols),
            .score_pool = try gpa.alloc(f32, scores),
            .probs_pool = try gpa.alloc(f32, scores),
            .attent_out_pool = try gpa.alloc(f32, max_T * d),
            .atten_proj_pool = try gpa.alloc(f32, max_T * d),
            .ln_2_pool = try gpa.alloc(f32, max_T * d),
            .fc_pool = try gpa.alloc(f32, max_T * m.hidden),
            .gelu_pool = try gpa.alloc(f32, max_T * m.hidden),
            .mlp_proj_pool = try gpa.alloc(f32, max_T * d),
            .ln_f_pool = try gpa.alloc(f32, max_T * d),
            // just the last row, so no max_T in it
            .logits_pool = try gpa.alloc(f32, m.wte.shape[0]),
        };
    }

    pub fn deinit(self: *State, gpa: std.mem.Allocator) void {
        gpa.free(self.x_pool);
        gpa.free(self.ln_pool);
        gpa.free(self.qkv_pool);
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
