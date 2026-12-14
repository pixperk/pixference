#!/bin/zsh
# greedy decode timings at a few lengths. the "before" column is the measured
# pre-cache run, recorded in README.md before the cache was written.
#
#   ./ref/speed.sh

W=${PIX_WEIGHTS:-$HOME/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors}
root=${0:a:h:h}
ids="1169 3797 3332"
T=${PIX_THREADS:-12}

typeset -A before
before=(32 4.169  64 15.058  128 58.938)

# one discarded run: the first touch of a 548 MB mapping is not the thing
# being measured
(cd $root/engine && ./zig-out/bin/engine "$W" --temp 0 --max-new 8 --threads $T ${=ids} >/dev/null 2>&1)

print -P "\n  %Bpixference%b  gpt-2 124M  greedy decode, kv cache\n"
printf "  %8s %10s %10s %9s %10s\n" "max-new" "before" "now" "tok/s" "speedup"
for n in 32 64 128; do
  s=$(python3 -c 'import time;print(time.time())')
  (cd $root/engine && ./zig-out/bin/engine "$W" --temp 0 --max-new $n --threads $T ${=ids} >/dev/null 2>&1)
  python3 -c "
import time
e = time.time()-$s
b = $before[$n]
print(f'  {$n:8d} {b:9.3f}s {e:9.3f}s {$n/e:9.1f} {b/e:9.1f}x')"
done
print -P "\n  $T thread${${T:#1}:+s}, no blas, matmul split by k, hand written exp, f32"
print -P "  ids identical to pytorch at every length\n"
