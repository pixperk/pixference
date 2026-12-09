# answer key for the GPT-2 forward pass.
#
# A from-scratch implementation using ONLY the raw tensors out of the
# safetensors file. No nn.Module, no GPT2Model. Same operations, same order,
# same shapes the Zig version has to produce, so every printed line is a
# checkpoint to bisect against.
#
# It cross-checks itself against HuggingFace at the end. If that line says
# False, the answer key is wrong and nothing below it should be trusted.
#
# Run:
#   cd ref && ./.venv/bin/python -I trace.py > trace_output.txt
#   cd ref && ./.venv/bin/python -I trace.py "your prompt here"
#
# The two GPT-2 details that are easy to get wrong, and are why this file
# exists rather than a call into transformers:
#
#   1. Conv1D stores weights as (in, out), so it is `x @ w + b` with NO
#      transpose. nn.Linear stores (out, in) and transposes. Getting this
#      backwards gives fluent garbage.
#   2. GPT-2 uses the tanh approximation of GELU, not the exact erf form.
#      They differ by about 1e-3, which is 10x the usual tolerance.

import math
import sys

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

D, H, L = 768, 12, 12          # width, heads, blocks
DK = D // H                    # 64, per-head width
EPS = 1e-5                     # config.json: layer_norm_epsilon

torch.set_printoptions(precision=6, sci_mode=False)
PROMPT = sys.argv[1] if len(sys.argv) > 1 else "the cat sat"


def layernorm(x, g, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)      # biased, divides by N
    return (x - mu) / torch.sqrt(var + EPS) * g + b


def gelu(x):
    # the tanh approximation. config.json says activation_function: gelu_new
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


def lin(x, w, b):
    return x @ w + b                                   # Conv1D: w is (in, out)


def show(label, t):
    flat = t.reshape(-1)
    n = min(4, flat.numel())
    vals = "  ".join(f"{v:12.6f}" for v in flat[:n].tolist())
    print(f"{label:34s} {str(tuple(t.shape)):16s} {vals}")


path = hf_hub_download("openai-community/gpt2", "model.safetensors")
W = {}
with safe_open(path, "pt") as f:
    for k in f.keys():
        W[k] = f.get_tensor(k).to(torch.float32)

tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
ids = tok(PROMPT)["input_ids"]
T = len(ids)

print("=" * 100)
print(f"prompt {PROMPT!r}")
print(f"tokens {ids}  pieces {[tok.decode([i]) for i in ids]}   T={T}")
print("=" * 100)

x = W["wte.weight"][ids] + W["wpe.weight"][:T]
show("0. wte[ids] + wpe[:T]", x)

for l in range(L):
    p = f"h.{l}."
    first = l == 0

    h = layernorm(x, W[p + "ln_1.weight"], W[p + "ln_1.bias"])
    if first:
        show("1. ln_1(x)", h)

    qkv = lin(h, W[p + "attn.c_attn.weight"], W[p + "attn.c_attn.bias"])
    if first:
        show("2. c_attn -> qkv", qkv)
    q, k, v = qkv.split(D, dim=-1)
    if first:
        show("3a. q", q)
        show("3b. k", k)
        show("3c. v", v)

    q = q.view(T, H, DK).transpose(0, 1)               # (H, T, DK)
    k = k.view(T, H, DK).transpose(0, 1)
    v = v.view(T, H, DK).transpose(0, 1)
    if first:
        show("4. reshaped to heads", q)

    scores = (q @ k.transpose(-2, -1)) / math.sqrt(DK)
    if first:
        show("5. q@k^T / sqrt(64)", scores)
    scores = scores + torch.full((T, T), float("-inf")).triu(diagonal=1)
    if first:
        show("6. + causal mask", scores)
    probs = torch.softmax(scores, dim=-1)
    if first:
        show("7. softmax", probs)
        print("    head 0 probability matrix, rows sum to 1:")
        for r in probs[0].tolist():
            print("      ", "  ".join(f"{c:8.4f}" for c in r))

    a = (probs @ v).transpose(0, 1).reshape(T, D)
    if first:
        show("8. probs@v, heads merged", a)
    a = lin(a, W[p + "attn.c_proj.weight"], W[p + "attn.c_proj.bias"])
    if first:
        show("9. attn.c_proj", a)
    x = x + a
    if first:
        show("10. x + attn  (residual)", x)

    h = layernorm(x, W[p + "ln_2.weight"], W[p + "ln_2.bias"])
    if first:
        show("11. ln_2(x)", h)
    h = lin(h, W[p + "mlp.c_fc.weight"], W[p + "mlp.c_fc.bias"])
    if first:
        show("12. c_fc 768->3072", h)
    h = gelu(h)
    if first:
        show("13. gelu", h)
    h = lin(h, W[p + "mlp.c_proj.weight"], W[p + "mlp.c_proj.bias"])
    if first:
        show("14. c_proj 3072->768", h)
    x = x + h
    if first:
        show("15. x + mlp  (residual)", x)
        print("-" * 100)

    show(f"    after block {l:2d}", x)

print("-" * 100)
x = layernorm(x, W["ln_f.weight"], W["ln_f.bias"])
show("16. ln_f(x)", x)
logits = x @ W["wte.weight"].T                          # weight tying: no lm_head
show("17. logits = x @ wte^T", logits)

last = logits[-1]
top = torch.topk(last, 5)
print()
print(f"top-5 next tokens after {PROMPT!r}:")
for sc, i in zip(top.values.tolist(), top.indices.tolist()):
    print(f"   id {i:6d}  {tok.decode([i])!r:14s} logit {sc:9.4f}")
print(f"   greedy pick -> {tok.decode([int(last.argmax())])!r}")

ref = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")
ref.eval()
with torch.no_grad():
    hf = ref(torch.tensor([ids])).logits[0]
print()
print("CROSS-CHECK vs huggingface GPT2LMHeadModel")
print(f"   max abs diff : {(hf - logits).abs().max().item():.3e}")
print(f"   match @ 1e-4 : {torch.allclose(hf, logits, atol=1e-4)}")
print("   (if that is False, this answer key is wrong. do not trust anything above.)")
