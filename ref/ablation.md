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
mmap, the quantize pass or the drift check. The harness uses it wherever it exists,
which is the last two rows. The other nine predate it, so those cells are the slope

$$\text{tok/s} = \frac{128 - 8}{t_{128} - t_{8}}$$

between runs at `--max-new 8` and `--max-new 128`, which cancels the same fixed
costs by subtraction instead. On `204962e`, the only commit where both can be
measured, they agree to 1.7% at twelve threads and to 11% at one, for the reason
set out below the table. The
figure is therefore an average over **positions 8 to 128**, which matters: decode
cost grows with sequence length, and the same build reads 988 tok/s over positions
3 to 9 and 309 over 258 to 385. Rows marked `--quant` in the step list
carry `q8_0` weights; every other row is f32 throughout.

![what each change bought](ablation.svg)

| step | commit | 1 thread | 3 threads | 12 threads | best | gain vs previous | ids |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kv cache, 1 scalar accumulator | `34f9ae8` | `47.8` | `na` | `na` | **47.8** | baseline | ok |
| matmulT: 4 x @Vector(4, f32) | `3d1cce9` | `114.3` | `na` | `na` | **114.3** | **2.39x** | ok |
| thread pool, matmulT by column | `cbf050d` | `113.0` | `124.7` | `104.6` | **124.7** | **1.09x** | ok |
| matmul split by j | `3690406` | `110.4` | `124.9` | `145.5` | **145.5** | **1.17x** | ok |
| matmul split by k at decode | `4d62836` | `110.4` | `219.0` | `268.3` | **268.3** | **1.84x** | ok |
| gelu as x*sigmoid, @exp | `2420a76` | `109.6` | `204.2` | `270.1` | **270.1** | **1.01x** | ok |
| expVec, hand written exp | `d204478` | `113.2` | `213.5` | `264.2` | **264.2** | **0.98x** | ok |
| q8_0 weights, one input at a time | `42226d7` | `127.5` | `278.6` | `409.0` | **409.0** | **1.55x** | q8 |
| q8_0 weights transposed at load | `19dd92f` | `133.5` | `285.4` | `745.8` | **745.8** | **1.82x** | q8 |
| vector accumulators in scores | `204962e` | `135.9` | `337.0` | `756.1` | **756.1** | **1.01x** | q8 |
| attention fused, split by head | `4b3467b` | `134.7` | `361.7` | `900.1` | **900.1** | **1.19x** | q8 |

Cumulative over the day 5 baseline: **18.83x**, 47.8 to 900.1 tok/s.

**The last two rows are measured on a different instrument from the nine above
them.** `204962e` is the first commit carrying the drift pass, which adds a
full-throttle second to every run, so the slope's two baselines inflate from
`0.28` s to `3.3` s at one thread while the measured interval stays near `1` s.
Measured both ways in the same session:

| threads | engine clock | slope | slope reads low by |
| --- | --- | --- | --- |
| 1 | `135.9` | `120.7` | 11.2% |
| 3 | `337.0` | `303.6` | 9.9% |
| 12 | `756.1` | `743.5` | 1.7% |

The error scales with how much of the run the drift pass is, which is the slope
method's own failure mode: it is only as good as the ratio between the interval
and the baseline subtracted out of it. The clock figures are in the table.

Taking the honest reading of `204962e`, the slope says `745.8` to `743.5`, which
is **1.00x**. That is not a null result about the change, it is this instrument
being the wrong one for it: positions 8 to 128 have a mean of 68, attention is
under a third of a token there, and a 15% improvement to a third is 4%, under the
table's own 3% comparability. The change shows up where it is resolvable: the
position slope went `6.87` to `5.88` us a cached position, confirmed
independently by `--prof` stage sums and by the whole-token fit.

`4b3467b` has no such problem. Both it and `204962e` are read off the engine's own
clock, so `756.1` to `900.1` is one instrument comparing two commits: **1.19x**,
and the only row since the transpose that this table can see at all. The same
change reads `5.08x` on the attention stage itself, because that stage is a fifth
of a token at this span and almost all of it at a long one. See the
[README](../README.md#decode-has-no-single-rate).

Two caveats on comparing cells. The sweep runs the rows in order, so later rows
are measured on a warmer machine than earlier ones, which understates them
slightly. And the whole sweep runs in one window, so the rows are comparable with
each other to about 3% but not with figures taken on another day.

The 16 scalar accumulator step is absent because it was never committed: it lived
in a scratchpad long enough to be measured and `3d1cce9` replaced it, so it cannot
be reproduced from history.
