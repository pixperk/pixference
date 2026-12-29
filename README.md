# pixference

An LLM inference engine written from scratch in Zig. No ML libraries, no BLAS,
no bindings. Every layer is written by hand and checked against PyTorch on the
same weights, because inference bugs do not crash. They quietly produce
plausible garbage.

The first target is GPT-2 small: 124,439,808 parameters, f32, 12 blocks, 768
wide, 50257 tokens of vocabulary.

## status

GPT-2 runs end to end at **912 tokens a second** with `q8_0` weights, and 325
with f32. Hand written kernels, no dependencies, and a correctness gate that
compares ids, logits and perplexity against PyTorch on the same weights.

That rate is decode, batch 1, greedy, f32 activations, twelve threads on an
M5 Pro, over positions 3 to 129 of a 3-token prompt, median of 21 runs with an
interquartile range of 2.5%. The engine times its own decode loop and prints the line itself, so
process start, the memory mapping and the quantize pass are not in it. Decode
slows as the sequence grows, so the span is part of the number: see
[decode has no single rate](#decode-has-no-single-rate).

```
safetensors loader   mmap, header parse, 160 tensors, layout validated
tensor type          shape, strides, views, transpose, materialise
kernels              embed, matmul, matmulT, layernorm, softmax, addBias,
                     gelu, addInto, scores, attnOut, attention, argmax
forward pass         all 12 blocks, checked stage by stage against PyTorch
generation           greedy, identical ids to PyTorch. 325 tok/s in f32
sampling             temperature, top-k, top-p. greedy is the tau = 0 limit
kv cache             prefill then decode. 20x at 128 tokens, more as it grows
simd                 @Vector(4, f32) accumulators in matmulT and scores
threads              a spinning pool. matmulT splits columns, matmul splits k,
                     attention splits (head, asker) rows
quantization         q8_0 at load, 494 MB of weights becomes 131 MB. 912 tok/s
correctness gate     ids, logits and perplexity vs pytorch, survives quantizing
profiler             --prof per kernel, --bandwidth and --flops for the roofs,
                     --dispatch for what a thread handoff costs
drift report         --quant prints perplexity f32 vs q8, no python needed
tokenizer            none yet. ids go in on the command line
```

The whole model is those functions. Nothing else computes anything.

## run it

Needs Zig `0.18.0-dev` (master). The `std.Io` interface changed recently, so a
tagged release will not compile this.

```sh
# get the weights, once
cd ref && ./.venv/bin/python -I peek.py
export PIX_WEIGHTS=$(ls ~/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/*/model.safetensors | head -1)

cd engine
zig build -Doptimize=ReleaseFast
./zig-out/bin/engine $PIX_WEIGHTS --threads 12 --quant 1169 3797 3332
zig build test
```

Build `ReleaseFast` before timing anything. A debug build is 31x slower,
`3.3` tok/s against `103` on one thread, because Zig bounds checks every one of
the 50 billion multiply-adds. `--threads` defaults to 1; every rate on this page
is `--threads 12`.

`ref/tok.py` converts ids both ways, and `ref/predict.sh` wires it to the
engine:

```sh
./ref/predict.sh "the cat sat" "Once upon a" "def fibonacci(n):"

  the cat sat                    ->  ' on'
  Once upon a                    ->  ' time'
  def fibonacci(n):              ->  '\n'
```

Python only tokenizes there. Every float is computed in Zig.

| flag | what it does | default |
| --- | --- | --- |
| `--temp F` | sampling temperature, 0 is greedy | `1.0` |
| `--top-k N` | keep the N most likely, 0 is off | `40` |
| `--top-p F` | keep the smallest set summing to F | `0.95` |
| `--seed N` | rng seed, so a run can be repeated | `42` |
| `--max-new N` | how many tokens to generate | `32` |
| `--threads N` | total threads including main | `1` |
| `--quant` | `q8_0` the matmul weights at load | off |

Seven more flags measure rather than generate: `--bandwidth`, `--flops`,
`--q8ops`, `--dispatch`, `--quant-check`, `--score` and `--prof`. Each one, and
every script in `ref/`, is documented in [docs/measuring.md](docs/measuring.md).

### every run states its terms

A bare tokens-a-second figure is not comparable with anything, so the engine
prints its own conditions and times its own loop:

```
weights q8_0 (32 weights a scale)  activations f32  batch 1  decode one token at a time
speed: 1.096 ms a token ; 912.0 tok/s ; 127 steps, positions 3..129
```

With `--quant` it also teacher-forces a fixed 183-token passage down both the
f32 and the q8 path in one process and compares perplexity:

```
drift: 183 tokens ; ppl f32 27.9515 ; q8 27.4639 ; -1.744% ; 1013ms
```

No Python in that, so it runs anywhere, and it reproduces `ref/gate.py`'s
verdict against PyTorch to four decimal places.

## the numbers

M5 Pro, no BLAS, batch 1, greedy, f32 activations, ids identical to PyTorch at
every stage.

### decode has no single rate

Decode gets slower as the sequence grows, because `scores` and `attn_out` walk
the whole KV cache and the cache gains a row every step. Same binary, same quiet
machine, `q8_0` on twelve threads, five runs a row, median:

| positions | ms a token | tok/s |
| --- | --- | --- |
| 3 to 9 | `1.001` | `999` |
| 10 to 33 | `1.044` | `958` |
| 34 to 65 | `1.156` | `865` |
| 66 to 129 | `1.257` | `796` |
| 130 to 193 | `1.350` | `741` |
| 194 to 257 | `1.578` | `634` |
| 258 to 385 | `1.623` | `616` |

Those are differences of the engine's own decode clock, so no startup cost is in
them. A least squares fit over the midpoints gives

$$t(\text{pos}) = 1.027 + 0.00206 \cdot \text{pos}\ \text{ms}$$

`1.027` ms is weight-bound and position-independent, `974` tok/s. Attention adds
`2.06` us for every position already in the cache, and overtakes the
weight-bound term at position 499. **The honest way to quote this engine is that
pair, or a rate with the span it covers.**

That slope has read `6.87`, then `5.88`, then `2.06`, and `--prof` is what said
where it went each time: `scores`, `softmax` and `attn_out` were 97% of it, and
nothing else in the forward pass depends on position at all. Fusing those three
into one kernel split by `(head, asker)` rows is what took it to `2.06`, and
[docs/decisions.md](docs/decisions.md) has the argument. The intercept has read
`0.974`, `0.927` and `1.027` across three sessions while only the
position-dependent half ever changed, so treat moves of that size as session
drift rather than results.

### the roof

A decode step reads about 495 MB of weights to produce one token, 131 MB
quantized, so every rate is only good or bad against how long that read takes.
`--bandwidth` measures it with the same bytes in the same order and no matmul in
the way:

| | GB/s | note |
| --- | --- | --- |
| one core, sixteen accumulator chains | `86.9` | what a serial kernel is measured against |
| one core, one accumulator | `8.5` | same bytes, same loop. Measures `fadd` latency, not memory |
| three threads | `187` | |
| twelve threads | `234` | 3.0x the bandwidth for 15x the threads |

Threads buy a share of one memory controller, not cores. And `8.5` against
`86.9` is the whole reason the kernels look the way they do.

### what each change bought

Each commit checked out into its own worktree and timed directly
(`ref/ablation.sh`), at `--max-new 8` and `--max-new 128`, five runs each,
median, reported as the slope $(128-8)/(t_{128}-t_8)$ so startup and prefill
cancel:

![what each change bought](ref/ablation.svg)

| step | commit | 1 thread | 3 threads | 12 threads | best | gain |
| --- | --- | --- | --- | --- | --- | --- |
| kv cache, one scalar accumulator | `34f9ae8` | `47.8` | na | na | **47.8** | baseline |
| `matmulT`: 4 x `@Vector(4, f32)` | `3d1cce9` | `114.3` | na | na | **114.3** | **2.39x** |
| thread pool, `matmulT` by column | `cbf050d` | `113.0` | `124.7` | `104.6` | **124.7** | **1.09x** |
| `matmul` split by `j` | `3690406` | `110.4` | `124.9` | `145.5` | **145.5** | **1.17x** |
| `matmul` split by `k` at decode | `4d62836` | `110.4` | `219.0` | `268.3` | **268.3** | **1.84x** |
| `gelu` as `x*sigmoid`, `@exp` | `2420a76` | `109.6` | `204.2` | `270.1` | **270.1** | **1.01x** |
| `expVec`, hand written `exp` | `d204478` | `113.2` | `213.5` | `264.2` | **264.2** | **0.98x** |
| `q8_0` weights, one input at a time | `42226d7` | `127.5` | `278.6` | `409.0` | **409.0** | **1.55x** |
| `q8_0` weights transposed at load | `19dd92f` | `133.5` | `285.4` | `745.8` | **745.8** | **1.82x** |
| `@Vector(4, f32)` accumulators in `scores` | `204962e` | `135.9` | `337.0` | `756.1` | **756.1** | **1.01x** |
| **attention fused, split by head** | `4b3467b` | `134.7` | `361.7` | `900.1` | **900.1** | **1.19x** |

`18.83x` over the day 5 baseline, `47.8` to `900.1`. The `na` cells are commits
where `--threads` did not exist yet, not measurements of zero.

**The last two rows are on a different instrument from the nine above them.**
`204962e` is the first commit that can time its own decode loop, so those two are
read off the engine's clock while the rest are wall-clock slopes. That makes
`204962e` itself unresolvable here, because it also carries the drift pass, which
inflates the slope's baselines from `0.28` s to `3.3` s at one thread: measured
both ways it reads `756.1` by clock and `743.5` by slope against the previous
row's `745.8`, so **1.00x** either way. Positions 8 to 128 have a mean of 68,
where attention is under a third of a token, and 15% off a third is 4%, under
this table's own 3% comparability.

`4b3467b` has no such problem. Both it and `204962e` are on the clock, so
`756.1` to `900.1` is one instrument comparing two commits: **1.19x**, and the
first row since the transpose that this table can see at all.
[ref/ablation.md](ref/ablation.md) has the working.

Three things the table says that the ordering does not:

**Read the 1-thread column downward**: `47.8`, `114.3`, `113.0`, `110.4`,
`110.4`, `109.6`, `113.2`, `127.5`, `133.5`, `135.9`, `134.7`. Flat after step 2.
Most of these changes do nothing on one core, and the climb from `114` to `264`
is entirely threads. Quantizing is the only one that moves the single-thread number,
because it is the only one that reads fewer bytes.

**The thread pool on its own was a regression at twelve threads**, `104.6`
against `113.0` on one. Eleven workers spinning taxes every kernel that is not
threaded, and the pool did not pay for itself until `matmul` was split too.

**Transposing the weights beat quantizing them**, `1.82x` against `1.55x`. The
format change cut the bytes 3.765x; storing the same bytes in the order the
kernel wants bought more. The layout was worth more than the format.

The full working for every row is in [PROGRESS.md](PROGRESS.md), and the
reasoning is in [docs/decisions.md](docs/decisions.md).

### what is left

**The weights.** Attention was two thirds of a long token and is now 18% of one
at position 194 and 3% at position 14. What remains is the `1.027` ms that does
not depend on position at all, and that is a read of 131 MB of `q8_0` weights.
`--prof --quant` at a short context, per token:

| stage | us | share | bytes | % of the 234 GB/s roof |
| --- | --- | --- | --- | --- |
| `logits` | `249` | 24.7% | 41.0 MB | **70%** |
| `fc` + `mlp_proj` | `411` | 40.7% | 56.6 MB | 59% |
| `qkv` + `attn_proj` | `231` | 22.9% | 33.7 MB | 62% |
| everything else | `118` | 11.7% | | |

The five matmuls are `890` us for all 131 MB, which is `147` GB/s, **63% of
roof**, against a floor of `0.561` ms if the read were perfect. So there is about
`1.8x` left before the format has to change, and then `q4_0` halves the bytes
again to a `0.28` ms floor.

The gap is not the inner loop. `--q8ops` clocks the quantized dot product at
`220.2` G weights a second against the memory roof's `220.3`, so in isolation it
is already at the roof. What is left is per-call overhead, pool dispatch, and the
`118` us that is not a matmul at all, which only became visible once everything
else got fast.

**Attention again, but later.** `attention` is `1.106` us a position across
twelve workers, so one worker is doing about `13` us of work a position where the
memory alone should cost `0.42`. Two things are left inside it: sixteen vector
accumulators held across the `t2` loop instead of 195 load-add-stores into `dst`,
and `expVec` in place of the scalar `@exp`. Both are small, both are measurable,
and neither is worth doing before the architecture changes.

Prefill still uses the f32 j-split, because the k-split's scratch is
`n x M x N` floats: 147 KB when `M` is 1 and 151 MB at a 1024-token prompt. It
keeps the slow split because the fast one needs too much memory.

## layout

```
engine/src/safetensors.zig   the container format: header lengths, dtypes, byte ranges
engine/src/tensors.zig       shape, strides, views, contiguity
engine/src/quant.zig         q8_0: the block format and the quantizer
engine/src/ops.zig           the kernels, grouped by what their shape means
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

`safetensors.zig` does not know that `wte.weight` exists, and `tensors.zig` does
not know what a matmul is. Anything model-specific lives above all three.

## reading further

| | |
| --- | --- |
| [docs/measuring.md](docs/measuring.md) | every flag and script, and how to read its output |
| [docs/decisions.md](docs/decisions.md) | why the engine is built this way, with the measurements that settled it |
| [PROGRESS.md](PROGRESS.md) | the running log, day by day |

## what comes next

A BPE tokenizer, so a prompt can be typed rather than spelled out in integers.
Then a Llama shaped model, then serving, then speculative decoding.

One piece at a time, each checked against Python before moving on.
