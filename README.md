# pixference

An LLM inference engine written from scratch in Zig. No ML libraries, no BLAS, no bindings. Every layer gets written by hand and checked against PyTorch on the same weights, because inference bugs do not crash, they quietly produce plausible garbage.

Target to start with is GPT-2 small: 124,439,808 parameters, f32, 12 blocks, 768 wide, 50257 tokens of vocabulary.

## status

GPT-2 runs end to end and generates. Eleven hand written kernels, no dependencies, and 32 greedy tokens that match PyTorch's token for token.

```
safetensors loader   mmap, header parse, 160 tensors, layout validated
tensor type          shape, strides, views, transpose, materialise
kernels              embed, matmul, matmulT, layernorm, softmax, addBias,
                     gelu, addInto, scores, attnOut, argmax
forward pass         all 12 blocks, checked stage by stage against PyTorch
generation           greedy, identical ids to PyTorch. 44 tokens/second
sampling             temperature, top-k, top-p. greedy is the tau = 0 limit
kv cache             prefill then decode. 20x at 128 tokens, more as it grows
tokenizer            none yet. ids go in on the command line
```

The whole model is those eleven functions. Nothing else computes anything.

## run it

Needs Zig `0.18.0-dev` (master). The `std.Io` interface changed recently, so a tagged release will not compile this.

```sh
# get the weights (once)
cd ref && ./.venv/bin/python -I peek.py

export PIX_WEIGHTS=$(ls ~/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/*/model.safetensors | head -1)

cd engine
zig build && ./zig-out/bin/engine $PIX_WEIGHTS 1169 3797 3332
zig build test     # 98 tests
zig build bench    # always ReleaseFast
```

There is no tokenizer yet, so token ids go in on the command line. `ref/tok.py`
converts both ways, and `ref/predict.sh` wires the two together:

```sh
./ref/predict.sh "the cat sat" "Once upon a" "def fibonacci(n):"

  the cat sat                    ->  ' on'
  Once upon a                    ->  ' time'
  def fibonacci(n):              ->  '\n'
```

Python only tokenizes there. Every float is computed in Zig.

```sh
zig build -Doptimize=ReleaseFast
./zig-out/bin/engine $PIX_WEIGHTS [options] <token id> [token id ...]

  --temp F      sampling temperature, 0 is greedy     (default 1.0)
  --top-k N     keep the N most likely, 0 is off      (default 40)
  --top-p F     keep the smallest set summing to F    (default 0.95)
  --seed N      rng seed, so a run can be repeated    (default 42)
  --max-new N   how many tokens to generate           (default 32)
```

The same prompt at three settings, 32 tokens each, seed 42:

```
--temp 0        the cat sat on the floor, and the cat was sitting on the
                floor. "I'm not sure what happened, but I think it was a
                cat that was

--temp 1        the cat sat firmly on his haunches as the terrified
--top-k 0       'disturbances' of the imagination had thawed at the
--top-p 1       encounter soaks into the simple smileys by the nurse

--temp 1        the cat sat against the window), he sat down next
(defaults)
```

Greedy loops, raw sampling rambles, and the two cuts sit between them. That is
the whole argument for top-k and top-p in three lines of output.

Build it `-Doptimize=ReleaseFast` before timing anything. The same 32 tokens in
a debug build run more than ten times slower, because Zig bounds checks every
one of the 50 billion multiply-adds.

The expected numbers come from `ref/`:

```sh
cd ref
./.venv/bin/python -I matmul_check.py        # matmul, exact
./.venv/bin/python -I trace.py > trace_output.txt   # every forward-pass intermediate
```

The binary prints every stage of block 0, then one line per block, then the
logits. The tail is the part that matters:

```
17. logits = x @ wte^T     shape { 3, 50257 }
  pos  0                 -33.102116   -31.863806   -35.059975   -34.732559
  pytorch row 0          -33.102116   -31.863813   -35.059978   -34.732552

top 5 after the prompt
  id    319   logit   -90.1340   pytorch id    319  ok
  id    287   logit   -90.8047   pytorch id    287  ok
  id    866   logit   -91.3166   pytorch id    866  ok
  id    612   logit   -91.7003   pytorch id    612  ok
  id    510   logit   -91.9176   pytorch id    510  ok
  greedy pick -> id 319
```

Worst column there is 7e-6, after 194 dependent floating point operations. It
will never be bit exact and it should not be: `matmulT` sums a 768 term dot
product in order, PyTorch sums it blocked and vectorized, so the rounding
differs. For scale, `ref/trace.py` is itself 1.1e-4 away from HuggingFace, so
the engine sits well inside the noise of its own answer key.

It still prints the loader's day one diagnostics above all that:

```
file size: 548105171
header size is 14283
the data buffer size : 548090880
tensors: 160
              wte.weight  F32 shape { 50257, 768 } bytes [287209472, 441598976) at file offset 287223763
h.0.attn.c_attn.bias: len 2304, first3 0.48033914 -0.5254326 -0.42926455
```

That last line is worth keeping. PyTorch reads the same bytes as
`0.4803391396999359, ...`. It differs on screen only because an f32 holds about
seven significant digits and PyTorch widens each one to f64 to print it. The bit
patterns are identical.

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

Generation, greedy, `--temp 0`, same prompt, wall clock:

```
 max-new    seconds      tok/s   ms per token
      32      4.169       7.68          130
      64     15.058       4.25          235
     128     58.938       2.17          461
```

Double the length, quadruple the total and double the per-token cost. That is
`O(n^2)` total and `O(n)` per token, because there is no KV cache yet: step `t`
re-runs the entire prefix, so it costs `t` times one token's work. The 128 token
run spends 723 GMAC to produce 128 tokens.

A cache makes a decode step cost the same at step 3 and step 128, about 124
MMAC. The prediction, recorded before the work: **59 seconds becomes 2 or 3, and
the `ms per token` column stops climbing.**

With the cache:

```
 max-new    seconds      tok/s   ms per token   speedup
      32      0.798      40.1           25.0      5.2x
      64      1.509      42.4           23.6     10.0x
     128      2.897      44.2           22.6     20.3x
```

The per-token column does not just stop climbing, it falls, because the 1.2 s
of mmap and first-touch now amortises over more tokens. The speedup keeps
growing with length because an `O(n^2)` term was removed, not reduced: at 512
tokens it would be around 80x.

Single core, no BLAS, no hand written SIMD, f32 throughout.

Loading, measured with a warm page cache:

```
mmap setup only              0.045 ms
mmap + touch every page     22.653 ms   (33,453 pages of 16 KB)
read into the heap          58.464 ms
```

## decisions

**mmap, not read.** Setup is 0.045 ms instead of 58 ms, and nothing is copied: the mapping points at the same physical pages the page cache already holds. The cost is that a page fault can now land mid matmul.

**`[]align(1) f32`, not `[]f32`.** The data buffer starts at byte 14291, and `14291 % 4 == 3`, so not one f32 in the file sits on a 4 byte boundary. Claiming otherwise panics in ReleaseSafe. Costs about 10% on vector loads, measured.

**Strides in elements, not bytes.** PyTorch and candle use elements, numpy and ggml use bytes. Elements, because `wte.stride()` then prints `(768, 1)` on both sides and the numbers can be compared directly at 1am.

**A fixed `[4]` for shape and strides.** Following ggml's `GGML_MAX_DIMS`. No allocation, so a `Tensor` is a plain value you can copy and return. Absent dimensions are stored as 1, which makes `numel()` one multiply.

**A tensor owns nothing.** It is a view, and not one function in `tensors.zig` touches an allocator. Whoever allocated the memory frees it, and kernels take a destination buffer, the way ggml does.

**An unmanaged hash map for the tensor table.** The managed one stores the allocator inside itself, and the loader copies its arena to a different address, leaving the map pointing at a dead stack slot. It works until the map grows, then it bus errors.

**The matmul demands contiguous operands.** Indexing a transposed view through strides reads correctly and runs 6x slower. Demanding contiguity forces the copy to be written at the call site, where a profiler can find it.

**Zero tolerance where nothing is computed.** The weights tests compare raw `u32` bit patterns, and the matmul check uses integer inputs chosen so every partial sum is exact. A tolerance is for absorbing error from arithmetic you do not control, and that starts at the forward pass.

**`matmulT`, not a materialised transpose.** Both operands walk stride 1 in the layout the file already has, so the unembedding skips a 154 MB copy made to read each number once.

**The bias is its own op.** llm.c seeds the accumulator with it; ggml keeps a separate add node so its matmul stays generic across thirty architectures. This follows ggml. The arithmetic is 0.1% of the matmul it follows, and the real price is a second pass over the output.

**Attention scores are `(n_heads, T, T)`.** Softmax normalises the last dimension, so the askee axis has to be last. That buffer is the only thing in the model growing as `T^2`: 432 bytes at three tokens, 50.3 MB per block at 1024.

**Attention is not a primitive.** The other eight kernels know nothing about transformers. `scores` and `attnOut` know about heads, about `qkv` being three projections glued side by side, and about causality, which is what makes the masked half free rather than an extra pass. The price is that both need a second form for a KV cache.

**The attention kernels take `n_q` and `n_kv`, not one `T`.** A cache means one
token asking against many, so the two counts differ and one fused `(T, 3d)`
tensor cannot express that. `scores(q, k, ...)` and `attnOut(probs, v, ...)`
count them separately, and the mask becomes `t2 > n_kv - n_q + t`, where
`n_kv - n_q` is just how many tokens were already cached. Prefill is the
`n_q == n_kv` case of the same code, so there is no second kernel: speculative
decoding, which verifies 8 drafts against a long cache, is `n_q = 8` and needs
nothing new.

**The sampler is a struct, not an op.** Every function in `ops.zig` is pure and
stateless. A sampler carries RNG state between calls, which is the only reason
two identical prefixes can produce two different tokens, so it gets its own
file. `temperature == 0` returns `argmax` as the limit of the formula rather
than a mode bolted on the side, which is what keeps `ref/greedy.py` usable as
an answer key forever.

**The nucleus cutoff, `(1-p)/(n-1)`.** Nothing below that can reach the
nucleus, provably, so cropping before the sort cannot change the output. It
drops 97% of the vocabulary on a confident position and 67% on an open-ended
one. Unlike top-k and top-p it is not a sampling decision at all, only a way to
sort 1,203 things instead of 50,257.

**Scale the dart, not the probabilities.** After the cuts the survivors sum to
`cum`, not 1. Multiplying the random coin by `cum` samples from exactly the
same distribution as dividing every survivor by it, in one multiply instead of
`n0` divides. Taken from llama2.c.

**One set of scratch buffers for all twelve blocks.** Every block has identical shapes, so block 0 sizes them all: ten allocations instead of a hundred and twenty. The residual stream is a single buffer that each block edits in place.

## layout

```
engine/src/safetensors.zig   the container format: header lengths, dtypes, byte ranges
engine/src/tensors.zig       shape, strides, views, contiguity
engine/src/ops.zig           the ten kernels, grouped by what their shape means
engine/src/config.zig        config.json next to the weights: heads, layers, eps
engine/src/main.zig          the CLI: arguments, the forward pass, diagnostics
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
tok.py            encode and decode, until pixference has its own BPE
gen.sh            one prompt through the engine, checked against pytorch
greedy.py         the generation answer key: greedy ids, one prompt or a REPL
predict.sh        tokenize, run the engine, decode the prediction
```

`greedy.py` is the stricter check of the two answer keys. `trace.py` compares
floats at 1e-4; greedy decoding has no randomness in it at all, so the engine's
token ids have to match PyTorch's **exactly**. One wrong float anywhere in
twelve blocks either tips an argmax or it does not, and when it does you read it
as a different word.

```sh
./.venv/bin/python -I greedy.py "the cat sat" 8    # one prompt
./.venv/bin/python -I greedy.py                    # a prompt at a time, ctrl-d to stop
./.venv/bin/python -I greedy.py -- 16              # the same, 16 tokens each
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

Three GPT-2 details are in there because they are the easy ones to get wrong,
and all three produce fluent garbage rather than a crash. `Conv1D` stores
weights as `(in, out)`, so it is `x @ w + b` with no transpose, unlike
`nn.Linear`. GPT-2 uses the tanh approximation of GELU, not the exact erf form,
which differ by about 1e-3, enough to miss a 1e-4 tolerance. And there is no
`lm_head` in the file at all: the weights are tied, so `wte` is both the
embedding table and the output layer. A logit is the dot product of the final
hidden state with that token's own embedding row.

## notes on the safetensors format

Three regions: an 8-byte little-endian length, a JSON header of that length, then tensor bytes packed back to back.

**There is no magic number.** The first eight bytes are the header length immediately, so nothing identifies the file as safetensors. The only check available is that the header must begin with `{`.

**Offsets are relative to the data buffer, not the file.** A tensor's `data_offsets` are measured from byte `8 + header_length`, so reading one means converting between two different zeros.

**Nine percent of the file is junk.** Twelve of the 160 tensors are `h.N.attn.bias`, each a `[1, 1, 1024, 1024]` causal mask stored as f32. That is 50 MB of a lower-triangular matrix of ones, generated here instead of read.

**Two invariants are checked on every load.** Each tensor's `end - begin` must equal the product of its shape times its dtype size, and sorted by offset the tensors must tile the data buffer exactly, no gaps and no overlaps. The second is a safety property: the format forbids gaps specifically to stop a file being simultaneously valid safetensors and something else.

## what comes next

A BPE tokenizer, so a prompt can be typed rather than spelled out in integers.
Then making it fast: SIMD, threads, cache-friendly layouts, quantization,
measured before and after each time. Then a Llama shaped model, then serving,
then speculative decoding.

One piece at a time, each checked against Python before moving on.
