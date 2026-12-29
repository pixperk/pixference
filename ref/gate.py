"""The check that survives quantization: ids, logits and perplexity vs pytorch.

    ./.venv/bin/python -I gate.py [--quant] dump.bin 1026 318 257 ...

`32/32 identical` is a hard equality check, and q8 weights break it on purpose.
This replaces it with three layers, loosest to strictest:

  1. ids       where the two argmax streams first disagree, teacher forced
  2. logits    every value against |d| <= ATOL + RTOL*|want|
  3. ppl       perplexity of the passage under each, which is the one that
               says whether the quantization is sane rather than merely close

With --quant the verdict comes from perplexity alone, because moving the logits
is what quantizing is for. Without it, ids must match exactly and no logit may
leave the bound.

dump.bin is the engine's --score output: T rows of V f32, row t being the
logits after consuming ids[0..t], which is what pytorch's logits[0, t] is too.
"""

import sys

import numpy as np
import torch
from transformers import GPT2LMHeadModel

# a single relative tolerance cannot work here: |logit| spans 0.0004 to 297 on
# this passage, so dividing by it reports 1.5e-4 for a 2.2e-4 slip on a logit of
# 1.4 that nothing would ever sample. numpy's form instead, so the bound grows
# with the value it is bounding.
#
# ATOL is set from the measurement, not picked: reordering a 768 term dot product
# moves these logits by at most 5.49e-4, which is 72 ulp at the median magnitude
# and 16% of them past 1e-4. Under this bound the tightest element sits at 24%.
ATOL = 1e-3
RTOL = 1e-5
PPL_TOL = 3.0  # percent, for the quantized run

argv = sys.argv[1:]
quant = "--quant" in argv
argv = [a for a in argv if a != "--quant"]
if len(argv) < 2:
    sys.exit(__doc__)

dump_path, ids = argv[0], [int(x) for x in argv[1:]]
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

# 2. logits. every value against its own bound, so a near-zero logit is held to
# ATOL and a logit of 297 is allowed a little more
abs_d = np.abs(got - want)
bound = ATOL + RTOL * np.abs(want)
over = abs_d > bound
# the headroom of the tightest element, so the margin is visible before it runs out
worst_frac = (abs_d / bound).max()
hot = np.unravel_index(abs_d.argmax(), abs_d.shape)
print(f"  logits       max abs {abs_d.max():.6f}  mean abs {abs_d.mean():.6f}"
      + ("" if quant else f"  over bound {int(over.sum())}"))
print(f"               worst at position {hot[0]}, token {hot[1]}: "
      f"engine {got[hot]:.5f}  pytorch {want[hot]:.5f}")
# in quant mode the bound is not the test, so reporting headroom against it
# would only ever print a number in the millions
if not quant:
    print(f"               tightest element is at {100*worst_frac:.0f}% of "
          f"atol {ATOL:.0e} + rtol {RTOL:.0e} * |want|")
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

# quantizing is meant to move the logits, so there the logit bound says nothing
# and perplexity is the whole verdict
if quant:
    ok = abs(drift) < PPL_TOL
    verdict = f"\033[32mq8 within {PPL_TOL:.0f}% of pytorch perplexity\033[0m" if ok else \
              f"\033[31mq8 perplexity moved {drift:+.3f}%, over {PPL_TOL:.0f}%\033[0m"
else:
    ok = not over.any() and same.all()
    if ok:
        verdict = "\033[32mwithin f32 tolerance\033[0m"
    elif not same.all():
        verdict = f"\033[31mids differ at {T - int(same.sum())} of {T} " \
                  f"positions\033[0m"
    else:
        n_bad = int(over.sum())
        verdict = f"\033[31m{n_bad} logit{'s' if n_bad > 1 else ''} over atol " \
                  f"{ATOL:.0e} + rtol {RTOL:.0e} * |want|\033[0m"
print(f"\n  {verdict}\n")
sys.exit(0 if ok else 1)
