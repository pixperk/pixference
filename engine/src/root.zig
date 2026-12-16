//! The pixference engine. By convention this is the module's root source file:
//! anything the CLI (or a test) should reach has to be re-exported from here.

pub const safetensors = @import("safetensors.zig");
pub const tensors = @import("tensors.zig");
pub const ops = @import("ops.zig");
pub const conf = @import("config.zig");
pub const sampler = @import("sampler.zig");
pub const model = @import("model.zig");
pub const prof = @import("prof.zig");
pub const pool = @import("pool.zig");
pub const quant = @import("quant.zig");

// `pub const x = @import(...)` is a LAZY declaration: Zig only analyses it when
// something uses it, so on its own it does not make that file's tests run.
// `zig build test` would report success while ignoring them entirely.
// This block forces the reference. Add a line here for every new module, and
// watch the test count go up when you do.

test {
    _ = safetensors;
    _ = tensors;
    _ = ops;
    _ = conf;
    _ = sampler;
    _ = model;
    _ = prof;
    _ = pool;
    _ = quant;
}
