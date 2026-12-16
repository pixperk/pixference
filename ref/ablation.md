# per-optimisation ablation

Each row is a separate `git worktree` at that commit, built with
`zig build -Doptimize=ReleaseFast`, 128 greedy tokens from ids `1169 3797 3332`,
five timed runs, median. The engine binary is invoked directly rather than through
each commit's `speed.sh`, which changed across the period. `ids` compares each
build's generated tokens against the current build's, which match PyTorch.

![what each change bought](ablation.svg)

| step | commit | 1 thread | 3 threads | 12 threads | best | gain vs previous | ids |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kv cache, 1 scalar accumulator | `34f9ae8` | `46.2` | `na` | `na` | **46.2** | baseline | ok |
| matmulT: 4 x @Vector(4, f32) | `3d1cce9` | `108.1` | `na` | `na` | **108.1** | **2.34x** | ok |
| thread pool, matmulT by column | `cbf050d` | `107.8` | `111.3` | `104.1` | **111.3** | **1.03x** | ok |
| matmul split by j | `3690406` | `106.4` | `115.2` | `132.7` | **132.7** | **1.19x** | ok |
| matmul split by k at decode | `4d62836` | `106.2` | `na` | `235.0` | **235.0** | **1.77x** | ok |
| gelu as x*sigmoid, @exp | `2420a76` | `106.8` | `na` | `235.0` | **235.0** | **1.00x** | ok |
| expVec, hand written exp | `d204478` | `109.2` | `na` | `255.8` | **255.8** | **1.09x** | ok |
| q8_0 weights, one input at a time | `42226d7` | `115.2` | `na` | `298.8` | **298.8** | **1.17x** | q8 |

Cumulative over the day 5 baseline: **6.47x**, 46.2 to 298.8 tok/s.

The 16 scalar accumulator step is absent because it was never committed: it lived
in a scratchpad long enough to be measured and `3d1cce9` replaced it, so it cannot
be reproduced from history.
