#!/bin/zsh
# one greedy token per prompt, straight through the zig engine.
# python only tokenizes: pixference does the whole forward pass.
#
#   ./ref/predict.sh "the cat sat" "My name is"

W=${PIX_WEIGHTS:-$HOME/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors}
root=${0:a:h:h}

print -P "\n  %Bpixference%b  gpt-2 124M  forward pass in zig\n"
for p in "$@"; do
  ids=$(cd $root/ref && ./.venv/bin/python -I tok.py encode "$p" 2>/dev/null)
  id=$(cd $root/engine && ./zig-out/bin/engine "$W" ${=ids} 2>&1 | grep "^  id " | head -1 | awk '{print $2}')
  tokstr=$(cd $root/ref && ./.venv/bin/python -I tok.py decode $id 2>/dev/null | awk '{$1=""; print substr($0,2)}')
  printf "  %-30s ->  %s\n" "$p" "$tokstr"
done
echo
