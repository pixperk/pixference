# answer key for the matmul.
#
# The inputs are small integers held in f32, chosen so that every product and
# every partial sum is an exact integer well under 2**24. That makes the whole
# matmul exact in f32, so the Zig side can be compared with ZERO tolerance
# instead of a 1e-4 fudge. Tolerances are for the forward pass, where 768
# additions happen in an order we do not control.
#
#   a[i] = (i % 7) - 3      in [-3, 3]
#   b[i] = (i % 5) - 2      in [-2, 2]
#   |C| <= K * 3 * 2 = 4608 for K = 768,   2**24 = 16777216
#
# Run:  cd ref && ./.venv/bin/python -I matmul_check.py

import torch

CASES = [
    ("small", 2, 3, 2),
    ("tall", 64, 768, 8),
    ("gpt2 qkv, 16 tokens", 16, 768, 2304),
]


def build(m, k, n):
    a = ((torch.arange(m * k, dtype=torch.float32) % 7) - 3).reshape(m, k)
    b = ((torch.arange(k * n, dtype=torch.float32) % 5) - 2).reshape(k, n)
    return a, b


for name, m, k, n in CASES:
    a, b = build(m, k, n)
    c = a @ b
    flat = c.flatten()
    # a few spot values plus the total: the spots catch a wrong element, the
    # total catches any indexing error that merely permutes the output.
    spots = [0, 1, n, flat.numel() // 2, flat.numel() - 1]
    print(f"{name}  ({m},{k}) @ ({k},{n}) -> ({m},{n})")
    print(f"    exact in f32: {bool((c == c.round()).all())}   max |C| = {c.abs().max().item():.0f}")
    for i in spots:
        print(f"    C.flat[{i}] = {flat[i].item():.0f}")
    print(f"    sum         = {flat.sum().item():.0f}")
    print(f"    sum of |C|  = {flat.abs().sum().item():.0f}")
    print()
