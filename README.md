# pixference

An LLM inference engine written from scratch in Zig. No ML libraries, no BLAS, no bindings. Every layer gets written by hand and checked against PyTorch on the same weights, because inference bugs do not crash, they quietly produce plausible garbage.

Target to start with is GPT-2 small: 124,439,808 parameters, f32, 12 blocks, 768 wide, 50257 tokens of vocabulary.

## status

Weights load and tensors work. The forward pass does not exist yet.

```
safetensors loader   mmap, header parse, 160 tensors, layout validated
tensor type          shape, strides, views, transpose, materialise
matmul               naive, single threaded, 37 GFLOP/s
forward pass         not started
```

## run it

Needs Zig `0.18.0-dev` (master). The `std.Io` interface changed recently, so a tagged release will not compile this.

```sh
# get the weights (once)
cd ref && ./.venv/bin/python -I peek.py

export PIX_WEIGHTS=$(ls ~/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/*/model.safetensors | head -1)

cd engine
zig build && ./zig-out/bin/engine $PIX_WEIGHTS
zig build test     # 38 tests
zig build bench    # always ReleaseFast
```

The expected numbers come from `ref/`:

```sh
cd ref
./.venv/bin/python -I matmul_check.py        # matmul, exact
./.venv/bin/python -I trace.py > trace_output.txt   # every forward-pass intermediate
```

Output:

```
file size: 548105171
header size is 14283
the data buffer size : 548090880
tensors: 160
              wte.weight  F32 shape { 50257, 768 } bytes [287209472, 441598976) at file offset 287223763
h.0.attn.c_attn.bias: len 2304, first3 0.48033914 -0.5254326 -0.42926455
wte.row(1169) len 768  first4 -0.051217552 -0.09815925 0.07473172 0.040497042
```

Those last two lines are the point. PyTorch reads the same bytes as `0.4803391396999359, ...` and `-0.0512175523, ...`. They differ on screen only because an f32 holds about seven significant digits and PyTorch widens each one to f64 to print it. The bit patterns are identical.

## benchmarks

M5 Pro, single core, no blocking, no hand written SIMD. `zig build bench`.

The inner loop is nonetheless 4-wide NEON: LLVM auto-vectorizes it, because every
iteration is independent. The assembly has five `fmul.4s`, five `fadd.4s` and zero
scalar float operations, and a hand written `@Vector(8, f32)` version measures the
same within noise.

```
matmul, naive, single threaded, no simd

decode, qkv projection        1x 768x2304     0.170 ms   20.77 GFLOP/s
decode, mlp up                1x 768x3072     0.166 ms   28.36 GFLOP/s
decode, logits                1x 768x50257    3.150 ms   24.51 GFLOP/s
prefill 128, qkv projection 128x 768x2304    12.450 ms   36.39 GFLOP/s
prefill 128, mlp up         128x 768x3072    16.200 ms   37.28 GFLOP/s
square 512                  512x 512x 512     7.115 ms   37.73 GFLOP/s
```

Decode is slower per FLOP than prefill, 20.8 against 36.4, because with one token there is no reuse: the whole weight matrix gets read to produce one row. That is the memory-bound regime, visible before a single line of the forward pass exists.

Loading, measured with a warm page cache:

```
mmap setup only              0.045 ms
mmap + touch every page     22.653 ms   (33,453 pages of 16 KB)
read into the heap          58.464 ms
```

## decisions

**mmap, not read.** Two separate wins. It defers, so setup is 0.045 ms instead of 58 ms. And it never copies: `read` moves 548 MB out of the page cache into the heap, while mmap maps the same physical pages. Even touching every page yourself is 2.6x faster than reading. The cost is that I/O scheduling now belongs to the kernel, and a page fault can land mid-matmul. Prefaulting deliberately costs 22.6 ms and buys a guarantee.

**`[]align(1) f32`, not `[]f32`.** GPT-2's safetensors header is not padded, so the data buffer starts at byte 14291, and `14291 % 4 == 3`. No f32 in that file sits on a 4-byte boundary. The type promises nothing about alignment rather than promising four and lying. Claiming otherwise panics in ReleaseSafe and is undefined in ReleaseFast. Costs 0% on scalar loads and about 10% on vector loads, measured.

**Strides in elements, not bytes.** PyTorch and candle use elements, numpy and ggml use bytes. Elements, because PyTorch is the reference implementation: `wte.stride()` prints `(768, 1)` on both sides and the numbers can be compared directly at 1am. The cost is one multiply the compiler folds into the addressing mode anyway.

**A fixed `[4]` for shape and strides, not a slice.** Following ggml's `GGML_MAX_DIMS = 4`. No allocation, so a `Tensor` is a plain value you can copy, return and put on the stack. Absent dimensions are stored as 1, which makes `numel()` one multiply and lets a generic walk be four unconditional loops instead of an odometer.

**A tensor owns nothing.** It is a view: data, shape, strides, rank. Not one function in `tensors.zig` touches an allocator, and there is no `deinit`. Whoever allocated the memory frees it, which is the archive for weights and the caller for everything else. Functions that produce data take a destination buffer, the way ggml kernels do.

**An unmanaged hash map for the tensor table.** The managed `std.StringHashMap` stores the allocator inside itself. The loader builds an arena on the stack, hands out `arena.allocator()`, then copies the arena into the returned struct at a different address, leaving the map holding a pointer to a dead stack slot. It works until the map grows, then it bus errors. `std.array_hash_map.String` stores no allocator, so there is nothing to dangle.

**The matmul demands contiguous operands.** A transposed view reads correctly but scattered, and indexing through strides would silently run 6x slower. Demanding contiguity forces the copy to be written at the call site, where a profiler can find it later.

**Zero tolerance where nothing is computed.** The weights tests compare raw `u32` bit patterns, not floats within 1e-4. The matmul cross-check uses small integer inputs chosen so every partial sum is exact in f32, so it compares exactly too. A tolerance is for absorbing error from arithmetic you do not control, and that starts at the forward pass.

## layout

```
engine/src/safetensors.zig   the container format: header lengths, dtypes, byte ranges
engine/src/tensors.zig       shape, strides, views, contiguity
engine/src/ops.zig           kernels. matmul today, more later
engine/src/main.zig          the CLI: arguments, diagnostics, exit codes
engine/src/bench.zig         zig build bench
engine/src/root.zig          the module's front door, re-exports only
ref/                         Python scripts that produce the expected numbers
PROGRESS.md                  a running log
```

`safetensors.zig` does not know that `wte.weight` exists, and `tensors.zig` does not know what a matmul is. Anything model-specific lives above all three.

`ref/` holds the answer keys, three scripts that print numbers the Zig side has to reproduce:

```
peek.py           downloads the weights, lists the tensors, prints first values
matmul_check.py   matmuls with integer inputs, so the comparison needs no tolerance
trace.py          a from-scratch GPT-2 forward pass, every intermediate printed
```

`trace.py` is the one that matters for the forward pass. It uses only the raw
tensors out of the file, no `nn.Module` and no `GPT2Model`, so every printed
line is a checkpoint to bisect against rather than a black box. It cross-checks
itself against HuggingFace at the end and says so:

```
CROSS-CHECK vs huggingface GPT2LMHeadModel
   max abs diff : 1.144e-04
   match @ 1e-4 : True
```

Two GPT-2 details are in there because they are the easy ones to get wrong, and
both produce fluent garbage rather than a crash. `Conv1D` stores weights as
`(in, out)`, so it is `x @ w + b` with no transpose, unlike `nn.Linear`. And
GPT-2 uses the tanh approximation of GELU, not the exact erf form, which differ
by about 1e-3.

## notes on the safetensors format

Three regions: an 8-byte little-endian length, a JSON header of that length, then tensor bytes packed back to back.

**There is no magic number.** The first eight bytes are the header length immediately, so nothing identifies the file as safetensors. The only check available is that the header must begin with `{`.

**Offsets are relative to the data buffer, not the file.** A tensor's `data_offsets` are measured from byte `8 + header_length`, so reading one means converting between two different zeros.

**Nine percent of the file is junk.** Twelve of the 160 tensors are `h.N.attn.bias`, each a `[1, 1, 1024, 1024]` causal mask stored as f32. That is 50 MB of a lower-triangular matrix of ones, generated here instead of read.

**Two invariants are checked on every load.** Each tensor's `end - begin` must equal the product of its shape times its dtype size, and sorted by offset the tensors must tile the data buffer exactly, no gaps and no overlaps. The second is a safety property: the format forbids gaps specifically to stop a file being simultaneously valid safetensors and something else.

## what comes next

The forward pass, then generation and a KV cache, then making it fast, then a modern architecture, then serving. One piece at a time, each checked against Python before moving on.
