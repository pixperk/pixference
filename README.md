# pixference

An LLM inference engine written from scratch in Zig. No ML libraries, no BLAS, no bindings. Every layer gets written by hand and checked against PyTorch on the same weights, because inference bugs do not crash, they quietly produce plausible garbage.

Target to start with is GPT-2 small: 124,439,808 parameters, f32, 12 blocks, 768 wide, 50257 tokens of vocabulary.

## status

GPT-2 runs end to end and **currently produces 739 tokens a second** with `q8_0`
weights, and 297 with f32 weights. Twelve hand written kernels, no dependencies,
and a correctness gate that compares ids, logits and perplexity against PyTorch on
the same weights.

That figure is decode, batch 1, greedy, f32 activations, twelve threads on an
M5 Pro, averaged over positions 3 to 129, median of nine runs. The engine times
its own decode loop and prints the line itself, so nothing in it is process
start, the memory mapping or the quantize pass. Decode slows down as the
sequence grows, so the span is part of the number: see
[decode has no single rate](#decode-has-no-single-rate).

```
safetensors loader   mmap, header parse, 160 tensors, layout validated
tensor type          shape, strides, views, transpose, materialise
kernels              embed, matmul, matmulT, layernorm, softmax, addBias,
                     gelu, addInto, scores, attnOut, argmax
forward pass         all 12 blocks, checked stage by stage against PyTorch
generation           greedy, identical ids to PyTorch. 297 tok/s in f32
sampling             temperature, top-k, top-p. greedy is the tau = 0 limit
kv cache             prefill then decode. 20x at 128 tokens, more as it grows
simd                 @Vector(4, f32) accumulators in matmulT. 73 of 80 GB/s
threads              a spinning pool. matmulT splits columns, matmul splits k
quantization         q8_0 at load, 494 MB of weights becomes 131 MB. 739 tok/s
correctness gate     ids, logits and perplexity vs pytorch, survives quantizing
profiler             --prof per kernel, --bandwidth and --flops for both roofs
drift report         --quant prints perplexity f32 vs q8, no python needed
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
# -Doptimize matters: Debug is 31x slower, 3.3 tok/s against 103 on one thread
zig build -Doptimize=ReleaseFast
# --threads defaults to 1. every tok/s on this page is --threads 12
./zig-out/bin/engine $PIX_WEIGHTS --threads 12 1169 3797 3332
zig build test     # 130 tests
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
  --threads N   total threads including main           (default 1)
  --quant       q8_0 the matmul weights at load        (slower start)
```

Six more flags exist for measuring rather than generating: `--bandwidth` and
`--flops` time the two roofs, `--q8ops` times the quantized inner loop,
`--quant-check` diffs the quantized weights against the f32 they came from,
`--score` dumps every position's logits for the gate, and `--prof` reports per
kernel nanoseconds. Every one of them, and every script in `ref/`, is documented
in [docs/measuring.md](docs/measuring.md).

Two lines come out of a normal run without asking. Every run states its terms,
because a bare tokens-a-second figure is not comparable with anything:

```
weights q8_0 (32 weights a scale)  activations f32  batch 1  decode one token at a time
speed: 1.352 ms a token ; 739.5 tok/s ; 127 steps, positions 3..129
```

`speed:` times the decode loop itself, so it never charges decode for process
start, the 548 MB mmap, the quantize pass or the drift check. And `--quant` adds

```
drift: 183 tokens ; ppl f32 27.9515 ; q8 27.4639 ; -1.744% ; 1013ms
```

which teacher-forces a fixed 183-token passage down both paths in one process and
compares perplexity. No Python, so it runs anywhere, and it reproduces
`ref/gate.py`'s verdict against PyTorch to four decimal places.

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

## the numbers

M5 Pro, no BLAS. GPT-2 124M, batch 1, greedy, f32 activations, ids identical to
PyTorch at every stage. Every rate is decode only, averaged over positions 3 to
129 of a 3-token prompt, and the last two rows carry `q8_0` weights while the rest
are f32 throughout. Decode cost grows with sequence length, so the span matters:
see [the position table](#decode-has-no-single-rate).

| stage | ms/token | tok/s | % of its roof |
| --- | --- | --- | --- |
| no cache, scalar | `460.5` | `2.2` | `1.3%` |
| + kv cache | `21.3` | `46.9` | `28.7%` |
| + 16 scalar accumulators in `matmulT` | `13.0` | `76.8` | `47.0%` |
| + `@Vector(4, f32)` accumulators | `9.51` | `105.2` | `64.2%` |
| + `matmulT` across 3 threads | `8.75` | `114.3` | `30.3%` |
| + `matmul` across 12 threads, j-split | `7.78` | `128.5` | `27.1%` |
| + `matmul` across 12 threads, k-split | `4.58` | `218.2` | `46.1%` |
| + `gelu` through a hand written `exp` | `4.36` | `229.4` | `48.4%` |
| + `q8_0` weights, one input at a time | `2.413` | `414` | `23.2%` |
| + the same weights stored transposed | `1.352` | `739` | `41.5%` |
| **one core, 81 GB/s** | `6.11` | `164` | roof for the first four |
| **three threads, 187 GB/s** | `2.65` | `378` | roof for row five |
| **twelve threads, 234 GB/s** | `2.11` | `473` | roof for rows six to eight |
| **twelve threads, q8_0, 234 GB/s** | `0.561` | `1783` | roof for the last two |

The four bold rows are not measurements of pixference. They are how fast this
machine reads the weights out of RAM, which is what one decode step has to do
whatever the code looks like. Everything above is measured against whichever of
them it was running on. The last one is the same bandwidth against 131 MB
instead of 495, which is the only line on this page that moves the roof rather
than approaching it.

### the roof

A decode step reads about 495 MB of weights to produce one token, so every
number above is only good or bad against how long reading 495 MB takes.
`--bandwidth` sums every f32 in the mapping and times it: the same bytes in the
same order with no matmul in the way. Warm, one core, sixteen independent
accumulator chains: `81` GB/s. With one accumulator instead of sixteen the same
loop reads `8.6` GB/s, because every add waits for the one before it; **that loop
measures floating point add latency, not memory.** Across the pool the ceiling
rises to `187` GB/s on three threads and `234` on twelve, which is 3.0x for 15x
the threads. Threads buy a share of one memory controller, not cores.

### decode has no single rate

Every rate on this page is an average over a span of positions, because decode
gets slower as the sequence grows. `scores` and `attn_out` walk the whole KV
cache, and the cache gains a row every step. Same binary, same quiet machine,
`q8_0` on twelve threads:

| positions | ms a token | tok/s |
| --- | --- | --- |
| 3 to 9 | `1.012` | `988` |
| 10 to 33 | `1.202` | `832` |
| 34 to 65 | `1.307` | `765` |
| 66 to 129 | `1.597` | `626` |
| 130 to 193 | `2.023` | `494` |
| 194 to 257 | `2.501` | `400` |
| 258 to 385 | `3.238` | `309` |

Those are differences of the engine's own decode clock, so no process start or
quantize pass is in them. A least squares fit over the midpoints gives

$$t(\text{pos}) = 0.974 + 0.00687 \cdot \text{pos}\ \text{ms}$$

so `0.974` ms is weight-bound and position-independent, `1027` tok/s, and
attention adds `6.87` us for every position already in the cache. The honest way
to quote this engine is that pair, or a rate with the span it covers.

`6.87` us a position is also the next thing to fix, and `--prof` says exactly
where it goes. Comparing mean position 14 with mean position 194, per position
per token: `scores` `3.495` us, `attn_out` `2.588` us, `softmax` `0.595` us.
That is `6.68` of the `6.87`, so **attention is 97% of the slope** and nothing
else in the forward pass depends on position.

Each of `scores` and `attn_out` reads $12 \times 768 \times 4 = 36.9$ KB a
position, one K row and one V row a block. Bytes over time gives `10.5` GB/s for
`scores` and `14.2` for `attn_out`, against a **single core** roof of `80` GB/s,
so they are **7.6x and 5.6x off it**. Both figures matter separately: all three
kernels are still serial, so vectorising buys the way up to 80 and threading
buys the way from 80 to 234. `10.5` GB/s is also the exact figure the first row
of the `matmulT` table reports for one accumulator, so `scores` is still running
that kernel. Past position 142 attention is the larger of the two terms.

### the optimisations

Each of these has its full working, with the code at every stage, in
[PROGRESS.md](PROGRESS.md). What each one actually bought, measured by checking
every commit out into its own worktree and timing the binary directly
(`ref/ablation.sh`). Each cell is measured at `--max-new 8` and `--max-new 128`,
five runs each, median, and reported as the slope $(128-8)/(t_{128}-t_8)$, so
process start, the 548 MB mmap, the quantize pass and prefill all cancel:

![what each change bought](ref/ablation.svg)

| step | commit | 1 thread | 3 threads | 12 threads | best | gain |
| --- | --- | --- | --- | --- | --- | --- |
| kv cache, one scalar accumulator | `34f9ae8` | `47.4` | na | na | **47.4** | baseline |
| `matmulT`: 4 x `@Vector(4, f32)` | `3d1cce9` | `113.0` | na | na | **113.0** | **2.38x** |
| thread pool, `matmulT` by column | `cbf050d` | `106.8` | `116.8` | `106.5` | **116.8** | **1.03x** |
| `matmul` split by `j` | `3690406` | `108.8` | `119.4` | `132.2` | **132.2** | **1.13x** |
| `matmul` split by `k` at decode | `4d62836` | `110.9` | `214.7` | `259.5` | **259.5** | **1.96x** |
| `gelu` as `x*sigmoid`, `@exp` | `2420a76` | `110.1` | `213.6` | `269.4` | **269.4** | **1.04x** |
| `expVec`, hand written `exp` | `d204478` | `113.6` | `228.0` | `302.0` | **302.0** | **1.12x** |
| `q8_0` weights, one input at a time | `42226d7` | `129.6` | `281.5` | `414.4` | **414.4** | **1.37x** |
| `q8_0` weights transposed at load | `19dd92f` | `135.4` | `337.9` | `729.9` | **729.9** | **1.76x** |

`15.40x` over the day 5 baseline, 47.4 to 729.9. Every f32 build generates the
same tokens as the current one, which match PyTorch; the two `q8_0` rows read `q8`
because quantizing moves near ties on purpose, and `ref/gate.sh --quant` is what
measures that instead. The `na` cells are commits where `--threads` did not exist
yet, not measurements of zero.

Two caveats worth knowing. The sweep runs the rows in order, so the later ones are
measured on a warmer machine than the early ones, which understates them slightly.
And the whole sweep ran in one window, so the rows are comparable with each other
to about 3%, but not with figures taken hours apart: the last row's `729.9` and the
`711` in the headline table are the same commit measured in two sessions by two
instruments.

Five things that table says and the narrative below does not:

**The `@Vector` accumulators are the largest single win before quantizing**,
`2.38x`, and they are the only change that works on a single thread.

**The thread pool, on its own, was a regression at twelve threads**: `106.5`
against `106.8` on one. It only earned anything at three, and it did not pay for
itself until `matmul` was split too, because eleven workers spinning on `isb` tax
every kernel that is not threaded.

**The sigmoid rewrite bought almost nothing end to end**, `1.04x`, which is
inside the sweep's own spread. It was a real `1.45x` on the kernel, `28.60` to
`19.68` us, but `gelu` was 6% of a token, so 45% of 6% disappeared. `expVec` is
the same shape: `13.8x` on the kernel, `1.12x` on the clock.

**Read the 1-thread column downward**: `47.4`, `113.0`, `106.8`, `108.8`, `110.9`,
`110.1`, `113.6`, `129.6`, `135.4`. It is flat after step 2. Most of the changes do
almost nothing on one core, and the entire climb from `113` to `302` is threads.
Quantizing is the only one that moves the single-thread number, `113.6` to `135.4`,
because it is the only one that reads fewer bytes.

**Transposing the weights beat quantizing them**, `1.76x` against `1.37x`. The
format change cut the bytes 3.765x and bought `1.37x`; storing the same bytes in
the order the kernel wants bought more, by not spilling 768 running sums to memory.
The layout was worth more than the format.

**The KV cache**, `460.5` to `21.3` ms. Without it, step `t` recomputes the whole
prefix: `O(n^2)` total and `O(n)` per token. The surprise was where the win
landed. Attention was never the expensive part at these lengths; the MLP was,
because it ran `t` times per step instead of once.

**Sixteen accumulators**, `21.3` to `13.0` ms. One `f32` accumulator serialises
the whole dot product on `fadd` latency. Sixteen independent chains let the
pipeline fill. It got 2.5x and stopped at a third of the roof.

**`@Vector(4, f32)` accumulators**, `13.0` to `9.51` ms. Declaring those sixteen
as four vectors rather than `[16]f32` changed nothing else: same loads, same
arithmetic, same number of chains. But a scalar `f32` sits in lane 0 of its own
register, so LLVM had been packing four of them together and scattering them back
every iteration, fifteen instructions of pure lane shuffling. **LLVM had already
vectorized both versions.** The 1.9x came from taking work away from it.

**A spinning thread pool**, `9.51` to `8.75` ms. `spawn` plus `join` costs `75` us
for five threads and a decode token makes 49 matmul calls, so the pool spawns
once and the workers spin on a generation counter. Zig's `std.Io.Queue` would be
shorter code and needs no memory ordering at all, and it costs `11.9` us a round
against `0.26`, because waking a parked thread is a kernel round trip.

**Splitting `k`, not `j`**, `7.78` to `4.58` ms. Splitting the output columns
across threads barely moved. One thread computing a twelfth of the columns takes
`145.59` us; the same thread computing **all** of them takes `136.64`. To compute
a single column you need every row, so no partition of `j` reduces the rows a
worker touches, and reading 256 bytes out of every 3072 byte row costs within 8%
of reading the whole matrix. Splitting `k` gives each worker one unbroken 786 KB
run instead, at the price of `n` private copies of the output row.

**A hand written `exp`**, `4.58` to `4.42` ms. `gelu` was `28.60` us a call at
`0.9` GB/s, three orders off the roof, because it was 3072 scalar transcendental
calls. Rewriting it as `x*sigmoid(2y)` is exact algebra and bought `1.45x`.
Rewriting the `exp` itself bought `13.8x`: split the exponent into a whole part,
which is free because it is the float's own exponent field, and a fraction on
`[-1/2, 1/2]`, where a five term Taylor series is f32 exact. `1.42` us a call,
`1.5` ulp. Five hypotheses for the gap died on the way; the cause turned out to
be that `@exp` in a `zig build` binary resolves to compiler_rt's `expf`, about
4x slower than the one `zig build-exe` binds.

### quantization

`q8_0` stores 32 weights as 32 `int8` plus one `f16` scale, 34 bytes where f32
used 128, so `3.765x` and not `4x`. The scale is the group's largest magnitude
over 127, which puts the loudest weight of every group exactly on `127` and
bounds every other one at half a step. Per 32 rather than per tensor because one
outlier otherwise sets the scale for everything: measured on `h.0.mlp.c_fc.weight`,
one scale for the whole tensor gives a mean absolute error of `0.009035` against
a typical weight of `0.0788`, and one scale per 32 gives `0.000689`, 13x better
for free.

The four matmul weights per block plus `wte` are quantized, 49 tensors and
123,532,032 weights, into one 131,252,784 byte slab. Every bias, both LayerNorms
per block, `wpe` and `ln_f` stay f32: together they are under 1 MB, and a
LayerNorm gain multiplies every element of a row, so an error there propagates
where a matmul weight's error is one term in a 768 long sum.

The whole thing cost `1.744%` of perplexity, `27.4639` against PyTorch's
`27.9514` on a fixed 183-token passage.

### what is left

Matmuls are `1016` of `1264` us a token at position 68, and **a fifth of decode
is everything else**: `scores` at `88` us, `attn_out` at `57`, softmax at `24`,
GELU at `16`, the LayerNorms and biases and the embedding making up the rest.
None of it was ever worth looking at before.

That fifth is a fifth only at short sequences. `scores` and `attn_out` are the
two lines that grow with position, so by position 320 they are roughly two
thirds of a token rather than a ninth, and every figure in this section is a
snapshot at one sequence length.

`logits` is now the single largest line at `259` us, a fifth of every token, for
one 41 MB read at 68% of roof. It is already one-output-at-a-time and already
split twelve ways, so it is near its floor unless the weights get smaller than
eight bits.

The four block matmuls sit at 51% of roof where the same kernel reached 72% when
it was only doing `logits`, which points at per-call overhead: at `N = 768` each
of twelve threads gets 64 rows, and the pool dispatch is no longer free next to
that. `attn_proj` moves 7.1 MB at 76 GB/s while `qkv` moves 21.2 MB at 108, same
kernel and 1.4x apart, which is the first thing to put under `otool`.

Prefill still uses the j-split and still f32, because the k-split's scratch is
`n x M x N` floats, 147 KB when `M` is 1 and 151 MB at a 1024-token prompt. It
keeps the slow split because the fast one needs too much memory, not because it
prefers it.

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

**A spinning pool, not `std.Io.Queue`.** The channel version is shorter code and needs no memory ordering at all, since `close()` replaces the stop flag and the queue does the publishing. It costs `11.9` us a round against `0.26`, which is 6% of today's token and 45% of a quantized one. Measured before choosing, and the chosen side has the worse code.

**The split is `(id+1)*N/n`, never `j0 + N/n`.** The second form drops the remainder: at `N = 50257` and four threads it silently skips one logit, which would almost never change an argmax and so would pass every test. The first form has no gaps and no overlap by construction.

**The pool is heap allocated and returns a `*Pool`.** Workers hold a pointer to it, so a `Pool` returned by value would leave every worker pointing at a dead stack slot. ggml does the same. One allocation for the life of the process, in exchange for a mistake that cannot be made.

**`forward` takes a `?*Pool`.** Null is the serial path, so `--threads 1` and "no pool at all" are the same code and there is one call site rather than a branch. The kernel tests still call the unthreaded `matmul` and `matmulT` and are untouched by any of it.

**The k-split scratch lives in the `Pool`, not in `State`.** The buffer is `n` copies of one output row, and `n` is the pool's own number, so putting it anywhere else means threading a second parameter through `forward` and all five call sites. It grows on demand and is freed in `deinit`. The cost is that `matmulPool` can now fail with `OutOfMemory`, so its error set is `(TensorError || std.mem.Allocator.Error)`.

**The k-split changes the answer, and that is accepted.** f32 addition is not associative, so summing in `n` groups and adding the groups is not the same arithmetic as one sweep. Measured, the relative difference against the serial path is `0` at one thread and about `1e-6` above it, against a `1e-4` tolerance, and 32 greedy tokens still match PyTorch exactly at 1, 3 and 12 threads. The consequence to remember is that **the logits now depend on `--threads`**, so the equality tests are at `M > 1` and the k-split path is tested to a tolerance instead.

**`gelu` keeps the tanh form, rewritten, not replaced.** GPT-2's `config.json` says `gelu_new`, the tanh approximation, and the weights were trained against it. The exact `erf` definition agrees to three decimals everywhere, so swapping it in produces plausible logits and subtly wrong text. The sigmoid rewrite is exact algebra, `2.6e-17` in f64; the `erf` form would be a different function.

**`expVec` clamps at ±80 instead of handling overflow.** ggml's `ggml_v_expf` spends half its length on the overflow and subnormal paths, because a general purpose `exp` must return the right `inf` and the right subnormal. `gelu` returns neither: past `z = 80` the answer is `x`, past `z = -80` it is `0`, and f32 cannot tell the difference. Clamping makes the whole fixup block unreachable, so it is not written. The cost is that `gelu(-12)` is now `-2.2e-34` rather than bit-exact `-0.0`, which is what one of the tests had been asserting.

**No lookup table.** ggml's `GGML_GELU_FP16` path indexes a 65536-entry f16 table, 128 KB. On a 64 KB L1 that thrashes the activations it is supposed to be helping, and the answer comes back at f16 precision, about three decimal digits, which will not survive a `1e-4` comparison against PyTorch.

**Two `ln2` constants, with the high half truncated.** One f32 `ln2` is accurate to `1.9e-9`, but it gets multiplied by `n`, and at `n = 115` the error reaches `2.19e-7`, four times coarser than f32 can represent. `0x1.62e4p-1` is `ln2` with its low 8 mantissa bits deliberately zeroed, so `n * hi` lands exactly on a representable float for any `n` up to 256, and `0x1.7f7d1cp-20` carries the remainder.

**`a.shape[0] == 1 and pl.n > 1`, two clauses for two different reasons.** The first keeps prefill off the k-split, which is the 151 MB memory guard. The second keeps `--threads 1` off it, which is purely to avoid allocating a one-slab scratch and copying it into `dst` for no reason; the k-split at `n = 1` is correct, just pointless.

**Quantize at load, not into a file format.** One pass over the mapping into a
heap slab, behind `--quant`, so both paths live in one binary and the f32
weights stay reachable for free: they are mmap views costing 7 KB of `Tensor`
structs. That is what lets one process compare the two kernels over the same
bytes, with the same allocator and the same pool, so every difference in the
output is the kernel. A `.q8` file would have been faster to start and would
have made that comparison a second binary.

**Quants and scales in two regions, not ggml's interleaved block.** ggml's
`block_q8_0` is `{ f16 d; i8 qs[32]; }`, 34 contiguous bytes, which puts the
scale in the same cache line as the weights it governs but starts every block at
a byte offset of `34g`. Every `@Vector` load would then be misaligned forever.
Two regions instead: 123.5 MB of quants, then 7.7 MB of scales. Because every
`N` is a multiple of 32, each tensor's quants start 32-byte aligned for free.
ggml ships fifteen formats and one generic `vec_dot`; this ships one.

**One slab, allocated centrally, with the slices as the offsets.** 49 tensors
mean 98 windows, and not one of them can be freed, because `free` needs the
slice `alloc` returned rather than a piece of its middle. So `QModel` holds the
slab and `deinit` is one call. Resolving the offsets once into the slices
themselves also means the kernel never recomputes an index, and a source and its
destination are written on the same line of `quantize`, where a mismatch is
visible rather than inferred.

**The block weights are stored transposed.** A quantized matmul that walks the
output axis innermost keeps `N` running sums live at once, and `N` is 768 or
3072 against 32 vector registers, so they live in memory and every four weights
pays a load and a store. In f32 that hid inside the wait for 494 MB of weights.
At 131 MB there is no wait left to hide it in, and the same kernel fell from 63%
of roof to 22%. Transposing at load puts the summed axis contiguous, so every
matmul uses the one-output-at-a-time kernel that `logits` already used: `414` to
`730` tok/s on the ablation's instrument, for one slower pass over the mapping at
startup, about 200 ms warm.

**Only the five matmul weights, and only at decode.** Prefill keeps the f32
j-split, because `M > 1` makes the k-split's scratch unbounded and because one
pass over the prompt is not where the time goes. So the guard is `n_q == 1`, not
`self.q != null`, and there is one quantized kernel rather than four.

**`32/32 identical` had to be replaced before the first weight was quantized.**
Greedy ids matching PyTorch exactly was the check that caught every bug of the
first week, and q8 breaks it on purpose. The replacement is three layers: ids
agreeing for as long as the distributions do, then max absolute and relative
difference over every logit at every position, then perplexity on a fixed
passage. Only the third one answers "is this still a good model", and it is the
only one that would catch a kernel that produces plausible numbers.

## layout

```
engine/src/safetensors.zig   the container format: header lengths, dtypes, byte ranges
engine/src/tensors.zig       shape, strides, views, contiguity
engine/src/quant.zig         q8_0: the block format and the quantizer
engine/src/ops.zig           the twelve kernels, grouped by what their shape means
engine/src/pool.zig          the worker pool: gen, done, and the barrier
engine/src/prof.zig          --prof, per kernel nanoseconds
engine/src/config.zig        config.json next to the weights: heads, layers, eps
engine/src/main.zig          the CLI: arguments, the forward pass, diagnostics
engine/src/bench.zig         zig build bench
engine/src/root.zig          the module's front door, re-exports only
ref/                         Python scripts that produce the expected numbers
docs/measuring.md            every flag and script, and how to read its output
PROGRESS.md                  a running log
```

`safetensors.zig` does not know that `wte.weight` exists, and `tensors.zig` does not know what a matmul is. Anything model-specific lives above all three.

`ref/` holds the answer keys, the scripts that print numbers the Zig side has to
reproduce, and the harnesses that time it:

```
peek.py           downloads the weights, lists the tensors, prints first values
matmul_check.py   matmuls with integer inputs, so the comparison needs no tolerance
trace.py          a from-scratch GPT-2 forward pass, every intermediate printed
greedy.py         the generation answer key: greedy ids, one prompt or a REPL
tok.py            encode and decode, until pixference has its own BPE
gate.py           ids, logits and perplexity vs pytorch, the check that survives q8
gate.sh           tokenize the passage, run the engine, run gate.py
passage.txt       183 tokens of public domain prose, fixed, so ppl is comparable
gen.sh            one prompt through the engine, checked against pytorch
predict.sh        tokenize, run the engine, decode the prediction
speed.sh          greedy decode at three lengths, PIX_THREADS picks the count
ablation.sh       every speed commit in its own worktree, built and timed
ablation_svg.py   draws ablation.svg from ablation.md, so the two cannot drift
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

The fifth of decode that is not matmul, which quantizing made visible by taking
the matmuls from 84.8% of a token down to 80% of a much shorter one. A BPE
tokenizer, so a prompt can be typed rather than spelled out in integers. Then a
Llama shaped model, then serving, then speculative decoding.

`q8_0` was the change that moved the roof rather than approaching it, and it is
done: 495 MB a token became 131, and 229 tok/s became 739.

One piece at a time, each checked against Python before moving on.
