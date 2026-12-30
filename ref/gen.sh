#!/bin/zsh
# one prompt, through the zig engine. greedy by default, so the pytorch check
# means something. any engine flag after the prompt is forwarded, and the
# check is skipped once the run is no longer greedy.
#
#   ./ref/gen.sh "the cat sat"
#   ./ref/gen.sh "what is the capital of france" --max-new 20
#   ./ref/gen.sh "once upon a time" --temp 0.8 --top-p 0.9 --seed 7

W=${PIX_WEIGHTS:-$HOME/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors}
root=${0:a:h:h}
prompt=${1:-"the cat sat"}
shift 2>/dev/null
flags=("$@")

# greedy unless the caller asked for something else
[[ " ${flags[*]} " == *" --temp "* ]] || flags=(--temp 0 $flags)
temp=0
for ((i = 1; i <= $#flags; i++)); do
  [[ $flags[i] == --temp ]] && temp=$flags[i+1]
done
[[ $temp == 0 || $temp == 0.0 ]] && greedy=1 || greedy=0

ids=$(cd $root/ref && ./.venv/bin/python -I tok.py encode "$prompt" 2>/dev/null)

out=$(cd $root/engine && ./zig-out/bin/engine "$W" $flags ${=ids} 2>&1)
got=$(echo $out | grep -o "next token -> [0-9]*" | awk '{print $4}' | tr '\n' ' ')
# the engine times its own decode loop, so no wall clock here. quoted, and
# anchored, because the quant line also contains the word "weights"
speed=$(echo "$out" | grep "^speed: " | sed 's/^speed: //')
terms=$(echo "$out" | grep "^weights ")

got=$(echo $got | tr -s ' ' | sed 's/ *$//')
n=$(echo $got | wc -w | tr -d ' ')
text=$(cd $root/ref && ./.venv/bin/python -I tok.py decode ${=ids} ${=got} 2>/dev/null \
        | sed "s/^ *[0-9]*  //" | python3 -c "import sys;print(''.join(eval(l) for l in sys.stdin))")

mode=$( ((greedy)) && echo "greedy" || echo "sampled at temp $temp" )
print -P "\n  %Bpixference%b  gpt-2 124M  $mode, written in zig\n"
printf "  prompt       %s\n" "'$prompt'"
printf "  ids          %s\n\n" "$ids"
# fold the ids alone, then hang them under a 15 wide label
label () { echo "$2" | fold -s -w 59 | sed "1s/^/  $1/; 2,\$s/^/               /"; }
label "pixference   " "$got"

if ((greedy)); then
  want=$(cd $root/ref && ./.venv/bin/python -I greedy.py "$prompt" $n 2>/dev/null \
          | grep "^generated" | sed 's/^generated *//' | tr -s ' ' | sed 's/ *$//')
  label "pytorch      " "$want"
  # q8 moves near ties on purpose, so an exact match is not the bar there and
  # red would be wrong. gate.sh --quant is what judges that, on perplexity
  agree=$(python3 -c "
g = '$got'.split(); w = '$want'.split()
n = min(len(g), len(w))
k = next((i for i in range(n) if g[i] != w[i]), n)
print(k)")
  if [[ "$got" == "$want" ]]; then
    print -P "  %F{green}$n/$n identical%f\n"
  elif [[ " ${flags[*]} " == *" --quant "* ]]; then
    print -P "  %F{yellow}$agree/$n identical, then q8 takes a different near tie%f"
    print -P "  %F{yellow}the q8 check is ./ref/gate.sh --quant, on perplexity%f\n"
  else
    print -P "  %F{red}MISMATCH at token $agree%f\n"
  fi
else
  # sampling draws from the distribution, so there is nothing to match
  print -P "\n  %F{yellow}no check: pytorch greedy is only the answer key at temp 0%f\n"
fi

printf "  %s\n" "$text" | tr -s '\n' | fold -s -w 72 | sed '2,$s/^/  /'
echo
printf "  %s new tokens, releasefast, no blas, kv cache\n" "$n"
[[ -n $terms ]] && printf "  %s\n" "$terms"
[[ -n $speed ]] && printf "  %s\n" "$speed"
echo
