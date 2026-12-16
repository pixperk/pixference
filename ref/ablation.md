# per-optimisation ablation

Each row is a separate `git worktree` at that commit, built with
`zig build -Doptimize=ReleaseFast`. The engine binary is invoked directly rather
than through each commit's `speed.sh`, which changed across the period. `ids`
compares each build's generated tokens against the current build's, which match
PyTorch.

**What the numbers are:** decode throughput, batch size 1, greedy, f32 activations,
on an Apple M5 Pro (5P + 10E), from the 3-token prompt `1169 3797 3332`, five timed
runs, median.

The engine now times its own decode loop and prints a `speed:` line, which is the
better instrument because it never charges decode for process start, the 548 MB
mmap, the quantize pass or the drift check. The harness uses it wherever it exists.
Every commit in the table below predates it, so each of these cells is the slope

$$\text{tok/s} = \frac{128 - 8}{t_{128} - t_{8}}$$

between runs at `--max-new 8` and `--max-new 128`, which cancels the same fixed
costs by subtraction instead. On `19dd92f`, where both can be measured, they agree
to 1.3%: `729.9` by slope against `739.5` off the engine's own clock. The
figure is therefore an average over **positions 8 to 128**, which matters: decode
cost grows with sequence length, and the same build reads 988 tok/s over positions
3 to 9 and 309 over 258 to 385. Rows marked `--quant` in the step list
carry `q8_0` weights; every other row is f32 throughout.

![what each change bought](ablation.svg)

| step | commit | 1 thread | 3 threads | 12 threads | best | gain vs previous | ids |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kv cache, 1 scalar accumulator | `34f9ae8` | `47.4` | `na` | `na` | **47.4** | baseline | ok |
| matmulT: 4 x @Vector(4, f32) | `3d1cce9` | `113.0` | `na` | `na` | **113.0** | **2.38x** | ok |
| thread pool, matmulT by column | `cbf050d` | `106.8` | `116.8` | `106.5` | **116.8** | **1.03x** | ok |
| matmul split by j | `3690406` | `108.8` | `119.4` | `132.2` | **132.2** | **1.13x** | ok |
| matmul split by k at decode | `4d62836` | `110.9` | `214.7` | `259.5` | **259.5** | **1.96x** | ok |
| gelu as x*sigmoid, @exp | `2420a76` | `110.1` | `213.6` | `269.4` | **269.4** | **1.04x** | ok |
| expVec, hand written exp | `d204478` | `113.6` | `228.0` | `302.0` | **302.0** | **1.12x** | ok |
| q8_0 weights, one input at a time | `42226d7` | `129.6` | `281.5` | `414.4` | **414.4** | **1.37x** | q8 |
| q8_0 weights transposed at load | `19dd92f` | `135.4` | `337.9` | `729.9` | **729.9** | **1.76x** | q8 |

Cumulative over the day 5 baseline: **15.40x**, 47.4 to 729.9 tok/s.

The 16 scalar accumulator step is absent because it was never committed: it lived
in a scratchpad long enough to be measured and `3d1cce9` replaced it, so it cannot
be reproduced from history.
