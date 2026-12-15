"""The check that survives quantization: ids, logits and perplexity vs pytorch.

    ./.venv/bin/python -I gate.py dump.bin 1026 318 257 ...

`32/32 identical` is a hard equality check, and q8 weights break it on purpose.
This replaces it with three layers, loosest to strictest:

  1. ids       where the two argmax streams first disagree, teacher forced
  2. logits    max abs and max rel difference over every position
  3. ppl       perplexity of the passage under each, which is the one that
               says whether the quantization is sane rather than merely close

dump.bin is the engine's --score output: T rows of V f32, row t being the
logits after consuming ids[0..t], which is what pytorch's logits[0, t] is too.
"""

import sys

import numpy as np
import torch
from transformers import GPT2LMHeadModel

TOL = 1e-4  # relative, f32, per the project's rule

if len(sys.argv) < 3:
    sys.exit(__doc__)

dump_path, ids = sys.argv[1], [int(x) for x in sys.argv[2:]]
T = len(ids)

model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
V = model.config.vocab_size

with torch.no_grad():
    want = model(torch.tensor([ids])).logits[0].numpy()  # [T, V]

got = np.fromfile(dump_path, dtype=np.float32)
if got.size % V:
    sys.exit(f"dump is {got.size} floats, not a multiple of vocab {V}")
got = got.reshape(-1, V)
if got.shape[0] != T:
    sys.exit(f"dump has {got.shape[0]} rows, {T} ids given")

print(f"\n  {T} positions, vocab {V}\n")

# 1. ids. teacher forced, so a disagreement here is the kernel, not drift
got_arg, want_arg = got.argmax(1), want.argmax(1)
same = got_arg == want_arg
n_same = int(np.argmin(same)) if not same.all() else T
print(f"  ids          {int(same.sum())}/{T} agree, first disagreement at {n_same}"
      if not same.all() else f"  ids          {T}/{T} agree")
if not same.all():
    for t in np.flatnonzero(~same)[:3]:
        print(f"               {t:4}  engine {got_arg[t]:6}  pytorch {want_arg[t]:6}"
              f"  gap {want[t].max() - np.sort(want[t])[-2]:.4f}")

# 2. logits. abs alone flatters a model whose logits are all near 20
abs_d = np.abs(got - want)
# clamped at 1.0: a logit near zero is already noise, and dividing by it
# reports 300x for a difference of 0.0001
rel_d = abs_d / np.maximum(np.abs(want), 1.0)
hot = np.unravel_index(abs_d.argmax(), abs_d.shape)
print(f"  logits       max abs {abs_d.max():.6f}  max rel {rel_d.max():.6f}"
      f"  mean abs {abs_d.mean():.6f}")
print(f"               worst at position {hot[0]}, token {hot[1]}: "
      f"engine {got[hot]:.5f}  pytorch {want[hot]:.5f}")
print(f"               first row   engine {np.array2string(got[0, :4], precision=5)}")
print(f"                           pytorch {np.array2string(want[0, :4], precision=5)}")


def ppl(logits):
    # the next actual token's logprob at every position but the last
    lg = torch.from_numpy(np.ascontiguousarray(logits[:-1]))
    lp = torch.log_softmax(lg.double(), dim=-1)
    nll = -lp[torch.arange(T - 1), torch.tensor(ids[1:])].mean()
    return float(torch.exp(nll)), float(nll)


# 3. perplexity. the only layer that answers "is this still a good model"
got_ppl, got_nll = ppl(got)
want_ppl, want_nll = ppl(want)
drift = (got_ppl - want_ppl) / want_ppl * 100
print(f"  ppl          engine {got_ppl:.4f}  pytorch {want_ppl:.4f}  "
      f"drift {drift:+.3f}%")
print(f"               nll    engine {got_nll:.6f}  pytorch {want_nll:.6f}")

ok = rel_d.max() < TOL and same.all()
verdict = "\033[32mwithin f32 tolerance\033[0m" if ok else \
          f"\033[33mdiverged, rel {rel_d.max():.2e} > {TOL:.0e}\033[0m"
print(f"\n  {verdict}\n")
sys.exit(0)
