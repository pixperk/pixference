"""The answer key for the generation loop: greedy, token ids, no sampling.

    ./.venv/bin/python -I greedy.py "the cat sat" 8    one prompt, then exit
    ./.venv/bin/python -I greedy.py                    a prompt at a time, ctrl-d to stop
    ./.venv/bin/python -I greedy.py -- 16              the same, 16 tokens each

Prints the ids the engine must reproduce exactly. Greedy has no randomness, so
this is a hard equality check, not a tolerance. The interactive mode loads the
model once, which is the slow part.
"""

import sys

import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

argv = sys.argv[1:]
one_shot = bool(argv) and argv[0] != "--"
prompt = argv[0] if one_shot else None
n_new = int(argv[1]) if one_shot and len(argv) > 1 else int(argv[1]) if len(argv) > 1 else 8

tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()


def run(text):
    ids = tok(text)["input_ids"]
    n_prompt = len(ids)
    for _ in range(n_new):
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0, -1]
        ids.append(int(logits.argmax()))

    print(f"prompt ids   {' '.join(str(i) for i in ids[:n_prompt])}")
    print(f"generated    {' '.join(str(i) for i in ids[n_prompt:])}")
    print(f"all ids      {' '.join(str(i) for i in ids)}")
    print(f"text         {tok.decode(ids)!r}")
    for i in ids[n_prompt:]:
        print(f"  {i:6}  {tok.decode([i])!r}")


if one_shot:
    print(f"prompt {prompt!r}")
    run(prompt)
else:
    print(f"{n_new} tokens per prompt. ctrl-d or ctrl-c to stop.")
    while True:
        try:
            text = input("\nprompt> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.strip():
            run(text)
