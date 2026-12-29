# every command, and what it measures

Why the engine is shaped this way is in [decisions.md](decisions.md); the
measured results are in the [README](../README.md#the-numbers).

Reference for the engine's flags and the scripts in `ref/`. Each entry says what
the command does, what it prints, and how to read the output.

## before anything

```zsh
# the weights, once. every script defaults to this path
python3 -c "from huggingface_hub import hf_hub_download as d; print(d('openai-community/gpt2','model.safetensors'))"
export PIX_WEIGHTS=$HOME/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors

# the python answer key
cd ref && python3 -m venv .venv && ./.venv/bin/pip install torch transformers safetensors huggingface_hub

# the engine. ALWAYS pass the optimize flag: the default is Debug and 31x slower
cd engine && zig build -Doptimize=ReleaseFast
zig build test --summary all
```

Every script accepts `PIX_WEIGHTS` and most accept `PIX_THREADS` (default 12).

## running the engine

```
engine <model.safetensors> [options] <token id> [token id ...]
```

Token ids, not text, because the BPE tokenizer is not written yet. `ref/tok.py`
converts. `1169 3797 3332` is `"the cat sat"`.

### generation

| flag | default | what it does |
| --- | --- | --- |
| `--temp F` | `1.0` | sampling temperature. `0` is greedy, and greedy is the only mode PyTorch can be checked against exactly |
| `--top-k N` | `40` | keep the N most likely, `0` turns it off |
| `--top-p F` | `0.95` | keep the smallest set of tokens summing to F |
| `--seed N` | `42` | rng seed, so a sampled run repeats |
| `--max-new N` | `32` | how many tokens to generate |
| `--threads N` | `1` | total threads including main. `1` means no pool is created at all |

`--threads` defaults to 1, so an out-of-the-box run is serial and slow. Pass
`--threads 12` for every number in this document.

### measurement

| flag | what it reports |
| --- | --- |
| `--bandwidth` | reads the whole 548 MB mapping and adds every float, cold then warm, then exits. **Not threaded**, so this is the one core roof: `86.9` GB/s on the `warm x16` pass. The third line, `warm x1`, runs the same bytes through a single accumulator and gets `8.5` GB/s, which is the serial dependency chain in isolation |
| `--dispatch` | times one pool fan-out and join with an empty job, 100,000 rounds per thread count, then exits. `0.23` us at four threads, `0.95` at twelve. It steps rather than scales, because `run` waits for the slowest worker and past four threads the pool lands on efficiency cores |
| `--flops` | times f32 FMA chains out of L1 and exits. The compute roof: 107.1 GFLOP/s on one thread, 1330.3 at twelve, against a theoretical $4 \times 4 \times 2 \times 4.2 = 134$ GFLOP/s a core |
| `--q8ops` | the same for the q8 path, i8 load plus convert plus FMA. Reports G weights a second: 220.2 at twelve threads, against the memory roof's 220.3, which is why `sdot` is the next lever |
| `--prof` | per-kernel timings, enabled after prefill so the table is decode only. Printed at exit, sorted by share |
| `--quant` | quantizes the five matmul weights to `q8_0` at load, then prints the drift (below) |
| `--quant-check` | quantizes, then dequantizes every tensor and diffs it against the f32 it came from, then exits. `over = 0` on all 49 means no weight exceeded its error bound |
| `--score P` | writes every position's logits to P, teacher forced, then exits. This is what `ref/gate.sh` diffs against PyTorch |

### reading the speed line

Every run that decodes at least one token ends with:

```
speed: 1.096 ms a token ; 912.0 tok/s ; 127 steps, positions 3..129
```

The clock starts after prefill and stops after the last step, and the steps are
counted rather than assumed, so this charges decode for decode only: not process
start, not the 548 MB mmap, not the `q8_0` quantize pass, not the drift check.
**Prefer this over timing the process.** Seven runs of the same command spread
under 2%, where a wall-clock slope spreads about 10%.

The position range matters and is printed for that reason. See the table at the
bottom of this page.

### reading the drift line

`--quant` prints, before generating anything:

```
quant: 123532032 weights ; 131252784 bytes ; 202.43ms
drift: 183 tokens ; ppl f32 27.9515 ; q8 27.4639 ; -1.744% ; 1034ms
```

The engine runs one teacher-forced pass over a fixed 183-token passage down each
path, same weights and same prompt, computes perplexity both ways in f64, and
reports the gap. `-1.744%` means the q8 model is slightly *less* perplexed by this
passage than the f32 model, which is noise in its favour, not an improvement.

These are the same figures `ref/gate.py` reports against PyTorch, which is the
point: the drift line needs no Python, so it works on a laptop with no venv, and
it agrees with the rigorous gate to four decimal places.

It costs about one second, two extra forward passes over 183 positions. It is on
whenever `--quant` is, and it cancels out of any slope measurement because it
appears identically in both runs.

## the scripts in `ref/`

### correctness

| script | what it checks |
| --- | --- |
| `./ref/gate.sh [flags]` | the gate that survives quantization. Teacher-forces `ref/passage.txt` through the engine, dumps the logits, and compares ids, logits and perplexity against PyTorch. Any engine flag is forwarded, so `./ref/gate.sh --quant` is the q8 verdict |
| `./ref/predict.sh "prompt" ...` | one greedy token per prompt through the engine. Python only tokenizes |
| `./ref/gen.sh "prompt" [flags]` | a full generation through the engine, greedy by default so the PyTorch check means something. The check is skipped once the run is sampled |
| `greedy.py` | the answer key for the generation loop. Prints the ids the engine must reproduce exactly. Greedy has no randomness, so this is equality, not tolerance |
| `trace.py` | the answer key for the forward pass, built from raw tensors with no `nn.Module`. Every printed line is a bisect checkpoint. It cross-checks itself against HuggingFace at the end: if that line says `False`, the answer key is wrong |
| `matmul_check.py` | the answer key for the matmul, with inputs chosen so every partial sum is an exact integer under $2^{24}$. Compared at **zero** tolerance, not 1e-4 |
| `peek.py` | what is inside the safetensors file: header length, tensor names, shapes |
| `tok.py` | the GPT-2 tokenizer, both directions, until pixference has its own BPE |

`gate.py` is the three-layer comparison `gate.sh` calls: where the argmax streams
first disagree, every logit against `|d| <= 1e-3 + 1e-5 * |want|`, and perplexity.

The bound is numpy's two-part form rather than one relative tolerance, because
`|logit|` spans `0.0004` to `297` on this passage and dividing by it reports a
`1.5e-4` relative error for a `2.2e-4` slip on a logit of `1.4` that nothing
would ever sample. `1e-3` comes from the measurement: reordering a 768 term dot
product moves these logits by at most `5.49e-4`, which is 72 ulp at the median
magnitude, and the gate prints how much of the budget the tightest element is
using so the margin is visible before it runs out.

**`--quant` changes which layer decides.** Moving the logits is what quantizing
is for, so there the bound says nothing and the verdict is perplexity, within 3%
of PyTorch. `gate.sh` forwards the flag for you, and exits non-zero when the
verdict is red either way.

### speed

| script | what it measures |
| --- | --- |
| `./ref/speed.sh` | the quick check: f32 and `q8_0` side by side, nine runs each, median, off the engine's own clock, then the drift line. `PIX_RUNS` and `PIX_N` override the run count and the token count |
| `./ref/ablation.sh` | the per-optimisation table. Checks out each commit into a throwaway worktree, builds it ReleaseFast, and times it. Never commits, never touches the working tree. Writes `ref/ablation.md` |
| `cd ref && python3 -I ablation_svg.py` | redraws `ref/ablation.svg` from the table in `ref/ablation.md`, so the chart cannot drift from the numbers |

`PIX_ONLY=<sha> ./ref/ablation.sh` measures a single step and splices it into the
existing table. The harness uses the engine's `speed:` line where the commit has
one and falls back to the slope where it does not.

**Read the `iqr` column in `speed.sh`, not `min-max`.** The interquartile range is
the trust indicator: under about 4% the machine was quiet enough to believe the
median. `min-max` is printed beside it and is usually larger for a dull reason:
about one run in twenty is descheduled and reads 20% low. A 21-run sample came
back `686 747 853 861 877 ... 897 901`, which is an IQR of 1.7% and a span of 24%.
Nineteen of the 21 were inside 5% of the median.

**Medians still move between sessions**, by more than the IQR inside one. Over an
afternoon of continuous twelve-thread measurement the `q8_0` median slid `936,
876, 889, 886, 884, 865, 851` while f32 went `322` to `285`, which is heat soak,
not code. Ten minutes of idle brought the same binary back to `912` and `325`.
Let the machine cool before taking a number you intend to publish.

## how decode speed is measured, and why it is a slope

Timing a whole process and dividing by the token count charges decode for things
that are not decode: process start, the 548 MB mmap, the `q8_0` quantize pass, and
prefill. At 128 tokens that overhead is about a third of the run.

So every speed figure here is measured twice and subtracted:

$$\text{tok/s} = \frac{128 - 8}{t_{128} - t_{8}}$$

Everything constant cancels, leaving only the 120 decode steps between them.

```zsh
# the measurement, by hand
for n in 8 128; do
  ./zig-out/bin/engine "$PIX_WEIGHTS" --temp 0 --max-new $n --threads 12 --quant 1169 3797 3332 >/dev/null
done
```

The engine's own `speed:` line does this better and needs no subtraction, so the
slope is only here because `ref/ablation.sh` has to measure old commits that
predate that line. Where both apply, trust `speed:`.

One trap worth knowing, because it cost an hour: adding the ~1 s drift pass to
every `--quant` run inflated both halves of the subtraction from about 0.3 s to
about 1.4 s. The difference it measures stayed at 0.12 s, so its relative error
blew up, and the same binary read 730, 804 and 966 tok/s on three attempts. A
slope is only as good as the ratio between the interval and the baseline it is
subtracted out of.

**The number depends on which positions you measure.** Decode cost grows with
sequence length, because `scores` and `attn_out` walk the whole KV cache and the
cache gains a row every step. Measured on one quiet machine, same binary:

| positions | ms a token | tok/s |
| --- | --- | --- |
| 3 to 9 | 1.001 | 999 |
| 10 to 33 | 1.044 | 958 |
| 34 to 65 | 1.156 | 865 |
| 66 to 129 | 1.257 | 796 |
| 130 to 193 | 1.350 | 741 |
| 194 to 257 | 1.578 | 634 |
| 258 to 385 | 1.623 | 616 |

Each row is a difference of the engine's own decode clock at two `--max-new`
values, nine runs each, median, so no startup cost is inside them. A least squares
fit over the midpoints gives

$$t(\text{pos}) = 1.027 + 0.00206 \cdot \text{pos}\ \text{ms}$$

so **1.027 ms** is weight-bound and position-independent, 974 tok/s, and attention
adds **2.06 us per cached position**, crossing the weight-bound term at position
499.

The intercept has read 0.974, 0.927 and 1.027 across three sessions while only the
position-dependent half ever changed, so treat moves of that size as session drift
rather than results. On the session that produced the row above, `logits` measured
6 to 8% slower a call than on the one before it.

`--prof` is what localises that slope, by comparing mean position 14 with mean
position 194:

| what ran | us a position, a token | when |
| --- | --- | --- |
| `scores` + `softmax` + `attn_out`, three serial kernels | 6.678 | 2026-12-17 |
| the same three, after vector accumulators in `scores` | 5.623 | 2026-12-17 |
| `attention`, fused and split by head across 12 workers | **1.106** | 2026-12-29 |

Divide a serial kernel by the **one core** roof, `86.9` GB/s, not by the twelve
thread `234`. That is how `scores` was caught: `36.9` KB a position over `3.495`
us is `10.5` GB/s, the exact figure the `matmulT` table reports for one
accumulator.

## quoting a number

State what it measures. A bare tokens-a-second figure cannot be compared with
anything. The full form:

> 912 tok/s decode, batch 1, greedy, `q8_0` weights with f32 activations, 12
> threads on an Apple M5 Pro, averaged over positions 3 to 129 of a 3-token prompt,
> median of 21 runs off the engine's own decode clock, interquartile range 2.5%.
