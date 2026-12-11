#!/bin/zsh
# one prompt, through the zig engine, checked against pytorch.
#
#   ./ref/gen.sh "the cat sat"

W=${PIX_WEIGHTS:-$HOME/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors}
root=${0:a:h:h}
prompt=${1:-"the cat sat"}

ids=$(cd $root/ref && ./.venv/bin/python -I tok.py encode "$prompt" 2>/dev/null)

start=$(python3 -c 'import time; print(time.time())')
got=$(cd $root/engine && ./zig-out/bin/engine "$W" ${=ids} 2>&1 \
        | grep -o "next token -> [0-9]*" | awk '{print $4}' | tr '\n' ' ')
secs=$(python3 -c "import time; print(f'{time.time()-$start:.2f}')")

got=$(echo $got | tr -s ' ' | sed 's/ *$//')
n=$(echo $got | wc -w | tr -d ' ')
want=$(cd $root/ref && ./.venv/bin/python -I greedy.py "$prompt" $n 2>/dev/null \
        | grep "^generated" | sed 's/^generated *//' | tr -s ' ' | sed 's/ *$//')
text=$(cd $root/ref && ./.venv/bin/python -I tok.py decode ${=ids} ${=got} 2>/dev/null \
        | sed "s/^ *[0-9]*  //" | python3 -c "import sys;print(''.join(eval(l) for l in sys.stdin))")

print -P "\n  %Bpixference%b  gpt-2 124M  greedy generation, written in zig\n"
printf "  prompt       %s\n" "'$prompt'"
printf "  ids          %s\n\n" "$ids"
# fold the ids alone, then hang them under a 15 wide label
label () { echo "$2" | fold -s -w 59 | sed "1s/^/  $1/; 2,\$s/^/               /"; }
label "pixference   " "$got"
label "pytorch      " "$want"
if [[ "$got" == "$want" ]]; then
  print -P "  %F{green}$n/$n identical%f\n"
else
  print -P "  %F{red}MISMATCH%f\n"
fi
printf "  %s\n" "$text" | tr -s '\n' | fold -s -w 72 | sed '2,$s/^/  /'
echo
printf "  %s new tokens in %ss, releasefast, single core, no blas, no kv cache\n\n" "$n" "$secs"
