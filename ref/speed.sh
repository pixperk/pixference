#!/bin/zsh
# decode rate off the engine's own clock, f32 and q8_0 side by side.
#
#   ./ref/speed.sh                 9 runs each, median
#   PIX_RUNS=3 ./ref/speed.sh      fewer, when you just want a sanity check
#   PIX_N=256 ./ref/speed.sh       a longer span, which reads slower on purpose
#
# the engine prints `speed:` itself, timed around the decode loop only, so none
# of this charges decode for process start, the 548 MB mmap or the quantize
# pass. a single run spreads about 5%, hence the median.

W=${PIX_WEIGHTS:-$HOME/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors}
root=${0:a:h:h}
ids="1169 3797 3332"
T=${PIX_THREADS:-12}
RUNS=${PIX_RUNS:-9}
N=${PIX_N:-128}
bin=$root/engine/zig-out/bin/engine

[[ -x $bin ]] || { print -P "  %F{red}no binary: cd engine && zig build -Doptimize=ReleaseFast%f"; exit 1 }

rate() { # $1 = extra flags; prints one tok/s reading
  $bin "$W" --temp 0 --max-new $N --threads $T ${=1} ${=ids} 2>&1 \
    | grep -o "; [0-9.]* tok/s" | tr -dc "0-9."
}

print -P "\n  %Bpixference%b  gpt-2 124M  decode rate, $RUNS runs, median\n"
printf "  %-8s %12s %10s %9s\n" "weights" "ms a token" "tok/s" "spread"

typeset -A best
for label flags in f32 "" q8_0 "--quant"; do
  $bin "$W" --temp 0 --max-new 8 --threads $T ${=flags} ${=ids} >/dev/null 2>&1  # warm, discarded
  s=()
  for r in {1..$RUNS}; do s+=$(rate "$flags"); done
  read -r ms tps spread <<<"$(python3 -c "
v = sorted(float(x) for x in '${s}'.split())
m = v[len(v)//2]
print(f'{1000/m:.3f} {m:.1f} {(v[-1]-v[0])/m*100:.1f}')")"
  printf "  %-8s %12s %10s %8s%%\n" "$label" "$ms" "$tps" "$spread"
  best[$label]=$tps
done

python3 -c "print(f'\n  q8_0 is {${best[q8_0]}/${best[f32]}:.2f}x f32')"
print -P "  batch 1, greedy, f32 activations, $T threads, positions 3..$((2 + N - 1))"
print -P "  decode cost grows with position: a longer PIX_N reads slower\n"

# the q8 verdict, printed by the engine after generation
$bin "$W" --temp 0 --max-new 8 --threads $T --quant ${=ids} 2>&1 | grep "^drift:" | sed 's/^/  /'
print ""
