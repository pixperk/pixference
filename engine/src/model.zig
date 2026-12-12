const std = @import("std");
const tensors = @import("tensors.zig");
const Tensor = tensors.Tensor;
const safetensors = @import("safetensors.zig");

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
