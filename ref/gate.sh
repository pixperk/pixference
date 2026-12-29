#!/bin/zsh
# the correctness gate that survives quantization. one teacher forced pass over
# a fixed passage, then ids, logits and perplexity against pytorch.
#
#   ./ref/gate.sh                     the stock passage, f32
#   ./ref/gate.sh --quant             once the kernel exists
#   PIX_PASSAGE=other.txt ./ref/gate.sh
#
# any engine flag given is forwarded, so this is how a quantized run gets
# compared with the f32 answer key.

W=${PIX_WEIGHTS:-$HOME/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors}
root=${0:a:h:h}
T=${PIX_THREADS:-12}
passage=${PIX_PASSAGE:-$root/ref/passage.txt}
dump=${${TMPDIR:-/tmp}%/}/pixference-logits.bin
flags=("$@")

ids=$(cd $root/ref && ./.venv/bin/python -I tok.py encode "$(cat $passage)" 2>/dev/null)
n=$(echo $ids | wc -w | tr -d ' ')

print -P "\n  %Bpixference%b  gpt-2 124M  correctness gate\n"
printf "  passage      %s, %s tokens\n" "${passage:t}" "$n"
printf "  flags        %s\n" "${flags[*]:-none}"

rm -f $dump
(cd $root/engine && ./zig-out/bin/engine "$W" --score $dump --threads $T $flags ${=ids} >/dev/null 2>&1) \
  || { print -P "  %F{red}engine failed%f\n"; exit 1 }
[[ -s $dump ]] || { print -P "  %F{red}no logits written to $dump%f\n"; exit 1 }

printf "  dump         %s, %s bytes\n" "$dump" "$(stat -f%z $dump)"
# gate.py judges a quantized run on perplexity instead of on logit closeness,
# so it has to be told which run this is
gflags=()
[[ " ${flags[*]} " == *" --quant "* ]] && gflags+=(--quant)
(cd $root/ref && ./.venv/bin/python -I gate.py $gflags $dump ${=ids} 2>/dev/null)
