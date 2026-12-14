# per-optimisation ablation

Each row is a separate `git worktree` at that commit, built with
`zig build -Doptimize=ReleaseFast`, 128 greedy tokens from ids `1169 3797 3332`,
five timed runs, median. The engine binary is invoked directly rather than through
each commit's `speed.sh`, which changed across the period. `ids` compares each
build's generated tokens against the current build's, which match PyTorch.

![what each change bought](ablation.svg)

| step | commit | 1 thread | 3 threads | 12 threads | best | gain vs previous | ids |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kv cache, 1 scalar accumulator | `34f9ae8` | `44.6` | na | na | **44.6** | baseline | ok |
| matmulT: 4 x @Vector(4, f32) | `3d1cce9` | `103.8` | na | na | **103.8** | **2.33x** | ok |
| thread pool, matmulT by column | `cbf050d` | `101.2` | `111.3` | `99.5` | **111.3** | **1.07x** | ok |
| matmul split by j | `3690406` | `100.2` | `115.2` | `127.9` | **127.9** | **1.15x** | ok |
| matmul split by k at decode | `4d62836` | `104.0` | na | `227.8` | **227.8** | **1.78x** | ok |
| gelu as x*sigmoid, @exp | `2420a76` | `105.0` | na | `225.3` | **225.3** | **0.99x** | ok |
| expVec, hand written exp | `d204478` | `104.8` | na | `238.5` | **238.5** | **1.06x** | ok |

Cumulative over the day 5 baseline: **5.35x**, 44.6 to 238.5 tok/s.

The 16 scalar accumulator step is absent because it was never committed: it lived
in a scratchpad long enough to be measured and `3d1cce9` replaced it, so it cannot
be reproduced from history.
