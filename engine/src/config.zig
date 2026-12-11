const std = @import("std");

pub const Config = struct { n_head: u64, n_layer: u64, n_embd: u64, n_ctx: u64, vocab_size: u64, layer_norm_epsilon: f32, eos_token_id: u64 };

pub fn load(gpa: std.mem.Allocator, io: std.Io, weights_path: []const u8) !Config {
    const dir = std.fs.path.dirname(weights_path) orelse ".";
    const full_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(full_path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, full_path, gpa, .limited(1 << 20));
    defer gpa.free(bytes);
    const parsed = try std.json.parseFromSlice(Config, gpa, bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    return parsed.value;
}

// -------------------------------------------------------------------------
// tests
// -------------------------------------------------------------------------

/// Writes a config.json and a stand-in weights file into a fresh temp dir and
/// returns a cwd-relative path to the weights, because `load` resolves the
/// config against the weights' own directory. Caller must `tmp.cleanup()`.
fn writeFixture(tmp: *std.testing.TmpDir, path_buf: []u8, json: []const u8) ![]const u8 {
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = json });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors", .data = "not a real file" });
    return std.fmt.bufPrint(path_buf, ".zig-cache/tmp/{s}/model.safetensors", .{tmp.sub_path});
}

test "load: reads the seven fields and ignores the rest" {
    // GPT-2's real config.json has 24 keys. Without ignore_unknown_fields the
    // parse dies on attn_pdrop, so the unknown keys here are the point of the
    // test, not decoration. The values are deliberately not GPT-2's, so a
    // hardcoded default could not pass.
    const json =
        \\{
        \\  "activation_function": "gelu_new",
        \\  "architectures": ["GPT2LMHeadModel"],
        \\  "attn_pdrop": 0.1,
        \\  "eos_token_id": 777,
        \\  "layer_norm_epsilon": 1e-05,
        \\  "n_ctx": 512,
        \\  "n_embd": 128,
        \\  "n_head": 4,
        \\  "n_layer": 6,
        \\  "task_specific_params": {"text-generation": {"do_sample": true}},
        \\  "vocab_size": 1000
        \\}
    ;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [128]u8 = undefined;
    const weights = try writeFixture(&tmp, &path_buf, json);

    const conf = try load(std.testing.allocator, std.testing.io, weights);

    try std.testing.expectEqual(@as(u64, 4), conf.n_head);
    try std.testing.expectEqual(@as(u64, 6), conf.n_layer);
    try std.testing.expectEqual(@as(u64, 128), conf.n_embd);
    try std.testing.expectEqual(@as(u64, 512), conf.n_ctx);
    try std.testing.expectEqual(@as(u64, 777), conf.eos_token_id);
    try std.testing.expectEqual(@as(u64, 1000), conf.vocab_size);

    // 1e-05 in exponent form has to land as a float, not 0, and not an error.
    // This is the value layernorm divides by, so a silent 0 would give inf.
    try std.testing.expectEqual(@as(f32, 1e-5), conf.layer_norm_epsilon);
    try std.testing.expect(conf.layer_norm_epsilon > 0);
}

test "load: the config is found next to the weights, not next to the cwd" {
    // The whole reason load() takes the weights path: point the binary at a
    // different snapshot directory and it must pick up that snapshot's config.
    const json =
        \\{"n_head": 25, "n_layer": 48, "n_embd": 1600, "n_ctx": 1024,
        \\ "vocab_size": 50257, "layer_norm_epsilon": 1e-05,
        \\ "eos_token_id": 50256}
    ;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [128]u8 = undefined;
    const weights = try writeFixture(&tmp, &path_buf, json);

    // gpt2-xl's numbers, from a directory that is not the cwd
    const conf = try load(std.testing.allocator, std.testing.io, weights);
    try std.testing.expectEqual(@as(u64, 25), conf.n_head);
    try std.testing.expectEqual(@as(u64, 1600), conf.n_embd);
    try std.testing.expectEqual(@as(u64, 64), conf.n_embd / conf.n_head);
}

test "load: a missing or malformed config is an error, not a crash" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [128]u8 = undefined;

    // no config.json at all, only the weights
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors", .data = "x" });
    const weights = try std.fmt.bufPrint(&path_buf, ".zig-cache/tmp/{s}/model.safetensors", .{tmp.sub_path});
    try std.testing.expectError(error.FileNotFound, load(std.testing.allocator, std.testing.io, weights));

    // present but missing a field we need: an error, not a zero
    var buf2: [128]u8 = undefined;
    const partial = try writeFixture(&tmp, &buf2, "{\"n_head\": 12}");
    try std.testing.expectError(error.MissingField, load(std.testing.allocator, std.testing.io, partial));
}
