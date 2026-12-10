"""gpt-2 tokenizer, both directions, until pixference has its own bpe.

    ./.venv/bin/python -I tok.py encode "the cat sat"
    ./.venv/bin/python -I tok.py decode 319 287 866
"""

import sys

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("openai-community/gpt2")

if len(sys.argv) < 3:
    sys.exit(__doc__)

mode, rest = sys.argv[1], sys.argv[2:]

if mode == "encode":
    ids = tok(" ".join(rest))["input_ids"]
    print(" ".join(str(i) for i in ids))
    print("pieces", [tok.decode([i]) for i in ids], file=sys.stderr)
elif mode == "decode":
    ids = [int(x) for x in rest]
    for i in ids:
        print(f"{i:6}  {tok.decode([i])!r}")
else:
    sys.exit(__doc__)
