# pixference

An LLM inference engine written from scratch in Zig. No ML libraries, no BLAS, no bindings. Every layer gets written by hand and checked against PyTorch on the same weights, because inference bugs do not crash, they quietly produce plausible garbage.

Target to start with is GPT-2 small: 124,439,808 parameters, f32, 12 blocks, 768 wide, 50257 tokens of vocabulary.

## status

GPT-2 runs end to end and generates at 218 tokens a second on twelve threads. Eleven hand written kernels, no dependencies, and 32 greedy tokens that match PyTorch's token for token.

```
safetensors loader   mmap, header parse, 160 tensors, layout validated
tensor type          shape, strides, views, transpose, materialise
kernels              embed, matmul, matmulT, layernorm, softmax, addBias,
                     gelu, addInto, scores, attnOut, argmax
forward pass         all 12 blocks, checked stage by stage against PyTorch
generation           greedy, identical ids to PyTorch. 218 tokens/second
sampling             temperature, top-k, top-p. greedy is the tau = 0 limit
kv cache             prefill then decode. 20x at 128 tokens, more as it grows
simd                 @Vector(4, f32) accumulators in matmulT. 73 of 80 GB/s
threads              a spinning pool. matmulT splits columns, matmul splits k
profiler             --prof, per kernel nanoseconds. --bandwidth, the roof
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
# --threads defaults to 1. the 218 tok/s on this page is --threads 12
./zig-out/bin/engine $PIX_WEIGHTS --threads 12 1169 3797 3332
zig build test     # 124 tests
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

## the numbers

M5 Pro, f32 throughout, no BLAS. GPT-2 124M, greedy, 128 tokens, ids identical
to PyTorch at every stage.

| stage | ms/token | tok/s | % of its roof |
| --- | --- | --- | --- |
| no cache, scalar | `460.5` | `2.2` | `1.3%` |
| + kv cache | `21.3` | `46.9` | `28.7%` |
| + 16 scalar accumulators in `matmulT` | `13.0` | `76.8` | `47.0%` |
| + `@Vector(4, f32)` accumulators | `9.51` | `105.2` | `64.2%` |
| + `matmulT` across 3 threads | `8.75` | `114.3` | `30.3%` |
| + `matmul` across 12 threads, j-split | `7.78` | `128.5` | `27.1%` |
| + `matmul` across 12 threads, k-split | `4.58` | `218.2` | `46.1%` |
| **one core, 81 GB/s** | `6.11` | `164` | roof for the first four |
| **three threads, 187 GB/s** | `2.65` | `378` | roof for row five |
| **twelve threads, 234 GB/s** | `2.11` | `473` | roof for the last two |

The three bold rows are not measurements of pixference. They are how fast this
machine reads 495 MB out of RAM, which is what one decode step has to do whatever
the code looks like. Everything above is measured against whichever of them it
was running on.

Threading raised the ceiling before it raised the floor. The first thread split,
`matmulT` only, moved 105 to 114 tok/s, 8.7%, while moving the roof from 165 to
378. The headroom it opened is what the k-split then collected: 114 to 218 with
no new instruction set and no fewer bytes.

### the roof

A decode step reads about 495 MB of weights to produce one token, so 22.6 ms is
only good or bad against how long reading 495 MB takes. `--bandwidth` sums every
f32 in the mapping and times it, which is the same bytes in the same order with
no matmul in the way:

| pass | ms | GB/s |
| --- | --- | --- |
| cold, 16 accumulators | `78.69` | `7.0` |
| warm, 16 accumulators | `6.75` | `81.2` |
| warm, 1 accumulator | `63.91` | `8.6` |

Cold pays page faults and the SSD; decode only ever pays warm. The two warm
passes differ in one thing: `warm x1` accumulates into one `f32`, `warm x16` into
sixteen. One accumulator means every add waits for the one before it, so the loop
runs at the speed of a single dependency chain. 137,022,720 adds at about two
cycles of `fadd` latency is 274 M cycles, which at 4.2 GHz is 65 ms. Measured:
63.91. **That loop measures floating point add latency, not memory.**

Sweeping the count shows where latency stops being the limit:

| accumulators | GB/s | |
| --- | --- | --- |
| 1 | `8.4` | |
| 2 | `15.8` | each doubling doubles the throughput |
| 4 | `30.8` | |
| 8 | `56.9` | |
| 10 | `64.8` | |
| 16 | `79.8` | plateau |
| 32 | `80.0` | |

Perfect doubling to ten, then flat. **80 GB/s, so the floor for one decode step
is 6.0 ms, or 165 tokens a second.** Twelve and twenty-four accumulators measure
`17.8` and `30.8` GB/s, reproducibly slower than eight, and this is not
explained here.

### where the time goes

`--prof` accumulates nanoseconds per kernel, enabled after prefill so the table
is decode only. 63 steps, with the cache in and nothing else done yet:

| stage | ms | share | calls | us/call |
| --- | --- | --- | --- | --- |
| `logits` | `924.27` | `68.98%` | 63 | `14670.94` |
| `fc` | `135.05` | `10.08%` | 756 | `178.64` |
| `mlp_proj` | `127.26` | `9.50%` | 756 | `168.33` |
| `qkv` | `83.34` | `6.22%` | 756 | `110.23` |
| `attn_proj` | `33.27` | `2.48%` | 756 | `44.01` |
| `gelu` | `18.13` | `1.35%` | 756 | `23.98` |
| everything else | `18.65` | `1.39%` | | |
| total | `1339.97` | | | `21.27` ms/token |

One `matmulT` call was **69% of decode**. The other fourteen kernels together are
under 2%: `gelu`, `softmax`, the residual adds and all 25 layernorms cost
essentially nothing, because they touch activations that are already in L1. Only
the five calls that read weights matter. Dividing each by the bytes it reads:

| call | kernel | us/call | MB | GB/s | % of roof |
| --- | --- | --- | --- | --- | --- |
| `logits` | `matmulT` | `14670.9` | `154.4` | `10.5` | `13%` |
| `qkv` | `matmul` | `110.2` | `7.08` | `64.2` | `80%` |
| `fc` | `matmul` | `178.6` | `9.44` | `52.8` | `66%` |
| `mlp_proj` | `matmul` | `168.3` | `9.44` | `56.1` | `70%` |
| `attn_proj` | `matmul` | `44.0` | `2.36` | `53.6` | `67%` |

`matmul` was already at two thirds of the roof. `matmulT` was at 13%, sitting on
top of the `8.6` GB/s that one accumulator measures. Same disease, two orders of
scale apart: its inner loop accumulates 768 products into a single `f32`.

One line in that table was a trap. `gelu` is 1.35% of decode there and **8.96%**
of it now, at `28.60` us against `23.98`. It never got slower. Everything around
it got 30x faster, and a kernel that costs nothing beside a 14.6 ms call is the
fifth largest line beside a 0.68 ms one. "Essentially nothing" was a statement
about the other kernels, not about `gelu`.

### matmulT, three versions

`(1, 768) @ (50257, 768)^T`, 154.4 MB read, once per token:

| version | us/call | GB/s | % of roof | share of decode |
| --- | --- | --- | --- | --- |
| one accumulator | `14671` | `10.5` | `13%` | `68.98%` |
| 16 scalar accumulators | `5843` | `26.4` | `33%` | `46.55%` |
| 4 x `@Vector(4, f32)` | `2132` | `73.0` | `91%` | `24.68%` |

Sixteen scalar accumulators gave 2.5x and stopped at a third of the roof. The
reason is in the assembly. `acc` was `[16]f32`, sixteen separate scalars, and on
arm64 a scalar `f32` occupies lane 0 of its own vector register with the other
three unused. To use `fadd.4s` at all, LLVM has to gather four of them into one
register, work, and scatter them back, every iteration. Fifteen instructions per
iteration existed only to move values between lanes:

| instruction | `[16]f32` | 4 x `@Vector(4, f32)` |
| --- | --- | --- |
| `mov.s` | 9 | 0 |
| `ld1.s` | 4 | 0 |
| `ext.16b` | 2 | 0 |

Declaring the accumulators as vectors changes nothing else: same loads, same
arithmetic, same number of independent chains (4 vectors x 4 lanes is the same
sixteen), same answer to five digits. It only means the running totals never
leave vector form, so the unpack happens once at `@reduce(.Add, v)` after the
loop instead of 96 times per dot product. On the same shape outside the engine,
`40.9` to `76.7` GB/s.

**LLVM had already vectorized both kernels.** The 1.9x came from taking work away
from it, not from adding SIMD.

The weights are `align(1)`: the data begins at byte 14291 of the file and 14291
is not a multiple of 4. A `@Vector(4, f32)` load normally demands 16-byte
alignment, so each load goes through `@as(*align(1) const V, @ptrCast(ptr)).*`,
which asks for an unaligned load. arm64 does those in hardware at no cost.

### threads

A fixed pool, `n - 1` workers spawned once at startup, plus main as worker 0.
`run` broadcasts one identical job to all of them; the only thing that differs is
an integer `id`, and each worker derives its own range from `(id, n)`. No queue,
no stealing, no coordination: a worker never asks what to do, it asks who it is.

| threads | ms/token | tok/s | |
| --- | --- | --- | --- |
| 1 | `9.66` | `103.5` | no pool at all |
| 2 | `7.08` | `141.3` | |
| 3 | `5.46` | `183.1` | |
| 4 | `5.57` | `179.5` | |
| 6 | `5.72` | `174.8` | the P/E dip |
| 8 | `5.22` | `191.5` | |
| 10 | `4.74` | `210.9` | |
| 12 | `4.58` | `218.2` | peak |
| 15 | `5.84` | `171.3` | |

Raw bandwidth over the same pool, summing 1 GiB with 16 vector chains per thread,
which is the ceiling every row above is measured against:

| threads | GB/s | per thread |
| --- | --- | --- |
| 1 | `81.0` | `81.0` |
| 3 | `187.1` | `62.4` |
| 8 | `224.9` | `28.1` |
| 12 | `234.1` | `19.5` |
| 15 | `239.5` | `16.0` |

**Threads buy a share of one memory controller, not cores.** Fifteen threads get
3.0x the bandwidth of one, not 15x. The dip at four to six is the 5 performance
plus 10 efficiency split: an equal division of columns plus a barrier means main
waits on whichever slice landed on an efficiency core.

### splitting k, not j

The first split, `matmulT` by output column, worked. The same split applied to
`matmul` barely moved: 128.5 tok/s against 105 serial, with twelve threads. The
reason is visible with no threads involved at all. One thread, no pool, computing
only the slice one worker would own, on `mlp_proj`'s shape, `K = 3072`, `N = 768`:

| slice | us | useful MB | GB/s |
| --- | --- | --- | --- |
| j, 1 of 1 | `136.64` | `9.44` | `69.1` |
| j, 1 of 2 | `285.88` | `4.72` | `16.5` |
| j, 1 of 4 | `284.97` | `2.36` | `8.3` |
| j, 1 of 12 | `145.59` | `0.79` | `5.4` |
| k, 1 of 1 | `134.19` | `9.44` | `70.3` |
| k, 1 of 2 | `65.19` | `4.72` | `72.4` |
| k, 1 of 4 | `31.86` | `2.36` | `74.1` |
| k, 1 of 12 | `10.74` | `0.79` | `73.2` |

One thread doing a twelfth of the columns takes `145.59` us. The same thread
doing **all** of them takes `136.64`. Twelve workers each take about `145` us and
finish together, which is why `mlp_proj` sat at `178` us however many threads it
had. The k-split halves and quarters and twelfths cleanly.

Why, with no matmul in it. Reads over one 9.44 MB buffer of 3072-byte rows:

| what | us | useful MB | GB/s |
| --- | --- | --- | --- |
| first `3072` B of every row | `109.96` | `9.44` | `85.8` |
| first `1536` B of every row | `221.01` | `4.72` | `21.4` |
| first `768` B of every row | `130.53` | `2.36` | `18.1` |
| first `256` B of every row | `101.61` | `0.79` | `7.7` |
| contiguous `0.79` MB | `8.87` | `0.79` | `88.6` |

**Touching a row costs the row.** Reading 256 bytes out of every 3072 takes
`101.61` us, within 8% of reading the entire 9.44 MB, and 11.5x what the same
0.79 MB costs laid out next to itself.

So the two splits are not two tilings of one problem. A single output column is a
sum over every row:

```
dst[j] = sum over k of a[k] * B[k][j]
```

Partitioning `j` partitions the index on the left, and leaves every worker
reading a thin stripe out of all 3072 rows. Partitioning `k` partitions **the sum
itself**, which gives worker `t` rows `tK/n` to `(t+1)K/n`, one unbroken 786 KB
run with no row shared and no row read in part. The cost is `n` private copies of
the output row and a reduction of `(n-1) x N` adds at the end, 0.1% of the
kernel's work.

| stage | us/call | GB/s | share of decode |
| --- | --- | --- | --- |
| `mlp_proj` | `67.14` | `141` | `21.02%` |
| `logits` | `682.89` | `226` | `17.82%` |
| `fc` | `56.81` | `166` | `17.79%` |
| `qkv` | `45.38` | `156` | `14.21%` |
| `gelu` | `28.60` | `0.9` | `8.96%` |
| `attn_proj` | `20.93` | `113` | `6.55%` |

The four `matmul` calls went from **80.1%** of decode to **59.6%**. `logits` at
`226` GB/s against a `234` GB/s roof is finished: nothing is left in it but
making the bytes smaller.

### why the pool spins

Spawning is too slow to do per call. 200 rounds of `spawn` plus `join` with an
empty body:

| threads | us per round |
| --- | --- |
| 1 | `41.1` |
| 2 | `36.0` |
| 4 | `62.2` |
| 5 | `75.0` |
| 8 | `120.7` |

A decode token makes 49 matmul calls, so 49 x 75 us is `3.7` ms of a `9.5` ms
token spent hiring threads. The pool therefore spawns `n - 1` workers once at
startup and never again. Each worker spins on a generation counter: `gen` counts
jobs handed out, every worker keeps a private `my_gen`, and work owed is the gap
between them. One writer, many readers, a private bookmark each, so claiming a
job writes nothing anyone else can see.

Zig does have channels, `std.Io.Queue`, with `close()` in place of Go's `select`.
Waking three workers and waiting for all three, 20000 rounds:

| | us per round | ms per token | of a 9.5 ms token | of a 1.3 ms token |
| --- | --- | --- | --- | --- |
| `std.Io.Queue` | `11.943` | `0.585` | `6.0%` | `45%` |
| `gen`/`done` spin | `0.260` | `0.013` | `0.13%` | `1.0%` |

The 12 us is not Zig being slow, it is the price of having been asleep: an empty
`getOne` parks the thread, and waking a parked thread is a kernel round trip.
6% of today's token is survivable, but the whole point of threading is to reach
the quantized token, and there a channel eats nearly half of it.

Spinning is not free either. Adding workers makes the **unthreaded** kernels
slower, because every worker burns a core on `isb` for the 88% of a token when
`matmulT` is not running:

| threads | `logits` us | `fc` us | `mlp_proj` us | `qkv` us |
| --- | --- | --- | --- | --- |
| 1 | `2372.88` | `195.98` | `184.25` | `123.44` |
| 3 | `1131.29` | `198.60` | `186.75` | `122.81` |
| 8 | `795.75` | `223.55` | `216.28` | `132.38` |
| 12 | `755.29` | `234.34` | `226.97` | `137.59` |

`matmulT` keeps scaling to twelve threads, where `755` us is `204.5` GB/s. But
`fc` gets 19% slower, `mlp_proj` 23%, `qkv` 11%. Going from three threads to
twelve saved `0.38` ms on `logits` and lost `1.09` ms everywhere else, so the
peak sat at three.

That prediction, **more threads only pay once `matmul` is threaded too**, is the
one thing on this page that was written before the measurement and then held: the
peak moved from three threads to twelve the same day `matmul` was split, and the
spin tax is still in the `4.58` ms number, paid and worth it.

### the test hole

Every `matmulT` test had `K` of 2, 3 or 4. The new wide path starts at `K >= 16`,
so it never executed, and a bug in it (an unroll index missing from both operand
subscripts) passed all 71 tests while the engine printed *"the next day, the next
day, the next day"*. The suite was not weak, it was aimed at the wrong `K`. There
is now a `K = 19` case, one full group through the wide path and three elements
through the tail, and it fails at index 0 on that bug.

### what is left

`gelu` is the next line down and it is not a memory problem. It touches 24.6 KB
and takes `28.60` us, which is `0.9` GB/s, three orders off the roof. It is 3072
scalar `std.math.tanh` calls per layer at 9.3 ns each, about 39 cycles. Nothing
about it is parallel-hard or memory-hard; it is a transcendental in a scalar loop.

The four threaded matmuls still run at 113 to 166 GB/s against 234, so there is
about 1.5x left in them. The largest single piece of that is prefill, which still
uses the j-split: the k-split's scratch is `n x M x N` floats, 147 KB when `M` is
1 and 151 MB at a 1024-token prompt. Prefill keeps the slow split because the
fast one needs too much memory, not because it prefers it. The fix is to k-split
a block of rows at a time so the scratch stays bounded.

After that, int8: the only change that moves the roof rather than approaching
it. `q8_0` is 34 bytes per 32 weights, so `3.76x` not `4x`, and it takes a decode
token from 495 MB to 131.6 MB.

### before the cache, and why

Kept for contrast. Without a cache, step `t` re-runs the whole prefix:

| max-new | seconds | tok/s | ms per token |
| --- | --- | --- | --- |
| 32 | `4.169` | `7.68` | `130` |
| 64 | `15.058` | `4.25` | `235` |
| 128 | `58.938` | `2.17` | `461` |

Double the length, quadruple the total and double the per-token cost: `O(n^2)`
total, `O(n)` per token. The 128 token run spends 723 GMAC to produce 128 tokens,
where a cached decode step costs about 124 MMAC at any position. The prediction,
recorded before the work: **59 seconds becomes 2 or 3, and the `ms per token`
column stops climbing.** It landed at 2.897, and the column fell rather than
flattening, because the 1.2 s of mmap and first touch now amortises over more
tokens.

### matmul alone, before any of this

`zig build bench`, the kernel on its own:

```
decode, qkv projection        1x 768x2304     0.170 ms   20.77 GFLOP/s
decode, mlp up                1x 768x3072     0.166 ms   28.36 GFLOP/s
decode, logits                1x 768x50257    3.150 ms   24.51 GFLOP/s
prefill 128, qkv projection 128x 768x2304    12.450 ms   36.39 GFLOP/s
prefill 128, mlp up         128x 768x3072    16.200 ms   37.28 GFLOP/s
square 512                  512x 512x 512     7.115 ms   37.73 GFLOP/s
```

Decode is slower per FLOP than prefill, 20.8 against 36.4, because with one token
there is no reuse: the whole weight matrix is read to produce one row. That is
the memory-bound regime, visible before a single line of the forward pass
existed, and it is why every number above is quoted in GB/s rather than GFLOP/s.

### loading

Warm page cache:

| | ms |
| --- | --- |
| mmap setup only | `0.045` |
| mmap + touch every page | `22.653` (33,453 pages of 16 KB) |
| read into the heap | `58.464` |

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

**`a.shape[0] == 1 and pl.n > 1`, two clauses for two different reasons.** The first keeps prefill off the k-split, which is the 151 MB memory guard. The second keeps `--threads 1` off it, which is purely to avoid allocating a one-slab scratch and copying it into `dst` for no reason; the k-split at `n = 1` is correct, just pointless.

## layout

```
engine/src/safetensors.zig   the container format: header lengths, dtypes, byte ranges
engine/src/tensors.zig       shape, strides, views, contiguity
engine/src/ops.zig           the eleven kernels, grouped by what their shape means
engine/src/pool.zig          the worker pool: gen, done, and the barrier
engine/src/prof.zig          --prof, per kernel nanoseconds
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

`gelu`, the largest line that is not bandwidth bound, at `0.9` GB/s and 8.96% of
decode. Then int8, the only change on the list that moves the roof instead of
approaching it. A BPE tokenizer, so a prompt can be typed rather than spelled out
in integers. Then a Llama shaped model, then serving, then speculative decoding.

One piece at a time, each checked against Python before moving on.
