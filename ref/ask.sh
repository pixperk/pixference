#!/bin/zsh
# a prompt in, the completion and the rate out, and nothing else on screen.
# gpt-2 124M is a base model: it continues text, it does not answer questions.
#
#   ./ref/ask.sh "The Eiffel Tower is located in the city of"
#   ./ref/ask.sh "once upon a time" --max-new 40 --temp 0.8
#
# any engine flag after the prompt is forwarded. q8_0 and 12 threads unless
# the caller says otherwise, because that is what the published rate uses.

W=${PIX_WEIGHTS:-$HOME/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors}
root=${0:a:h:h}
prompt=${1:-"The Eiffel Tower is located in the city of"}
shift 2>/dev/null
flags=("$@")
[[ " ${flags[*]} " == *" --temp "* ]] || flags=(--temp 0 $flags)
[[ " ${flags[*]} " == *" --threads "* ]] || flags=(--threads 12 $flags)
[[ " ${flags[*]} " == *" --max-new "* ]] || flags=(--max-new 10 $flags)
[[ " ${flags[*]} " == *" --quant "* ]] || flags=(--quant $flags)

ids=$(cd $root/ref && ./.venv/bin/python -I tok.py encode "$prompt" 2>/dev/null)
out=$(cd $root/engine && ./zig-out/bin/engine "$W" $flags ${=ids} 2>&1)
got=$(echo $out | grep -o "next token -> [0-9]*" | awk '{print $4}' | tr '\n' ' ')
# tok.py decode prints one id and repr a line, so flatten it back to text
answer=$(cd $root/ref && ./.venv/bin/python -I tok.py decode ${=got} 2>/dev/null \
          | sed "s/^ *[0-9]*  //" \
          | python3 -c "import sys;print(''.join(eval(l) for l in sys.stdin))")
speed=$(echo "$out" | grep "^speed: " | sed 's/^speed: //')
weights=$(echo "$out" | grep "^weights " | awk '{print $2}')

print -P "\n  %Bpixference%b  gpt-2 124M  $weights weights, written in zig\n"
print -P "  %F{green}>%f $prompt%B$answer%b\n"
print -P "  %F{cyan}$speed%f\n"
