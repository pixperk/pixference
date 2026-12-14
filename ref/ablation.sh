#!/bin/zsh
# per-optimisation speed table, measured by checking out each commit into a
# throwaway worktree. never commits, never touches the working tree.
#
#   ./ref/ablation.sh            writes ref/ablation.md
#
# the engine binary is invoked directly rather than through each commit's own
# speed.sh, because speed.sh changed across the period and would not be the
# same instrument at every row.

set -e
W=${PIX_WEIGHTS:-$HOME/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors}
root=${0:a:h:h}
work=${PIX_WORK:-/private/tmp/claude-501/s/744575024260/scratchpad/abl}
ids="1169 3797 3332"
N=128
RUNS=5
out=$root/ref/ablation.md

# step label, commit, whether --threads exists
# fields are |-separated: labels contain colons
steps=(
  "kv cache, 1 scalar accumulator|34f9ae8|0"
  "matmulT: 4 x @Vector(4, f32)|3d1cce9|0"
  "thread pool, matmulT by column|cbf050d|1"
  "matmul split by j|3690406|1"
  "matmul split by k at decode|4d62836|1"
  "gelu as x*sigmoid, @exp|2420a76|1"
  "expVec, hand written exp|d204478|1"
)

# PIX_ONLY=<sha> measures a single step and appends to the existing rows
if [[ -n $PIX_ONLY ]]; then
  steps=(${(M)steps:#*\|$PIX_ONLY\|*})
  [[ -n $steps ]] || { print "no step for $PIX_ONLY"; exit 1 }
fi

mkdir -p $work
[[ -z $PIX_ONLY ]] && rm -f $work/rows.txt

# the reference ids, from the working tree's already verified build
ref_ids=$(cd $root/engine && ./zig-out/bin/engine "$W" --temp 0 --max-new 32 --threads 1 ${=ids} 2>&1 \
            | grep -o "next token -> [0-9]*" | awk '{print $4}' | tr '\n' ' ')
print "reference ids: $ref_ids" > $work/log.txt

median() { print -l $@ | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}'; }

for entry in $steps; do
  label=${entry%%\|*}
  rest=${entry#*\|}
  sha=${rest%%\|*}
  has_threads=${rest#*\|}
  dir=$work/$sha

  print "\n=== $label ($sha) ===" | tee -a $work/log.txt
  rm -rf $dir
  git -C $root worktree add --detach $dir $sha >>$work/log.txt 2>&1 || {
    print "$label|$sha|BUILD|BUILD|worktree failed" >> $work/rows.txt; continue
  }

  if ! (cd $dir/engine && zig build -Doptimize=ReleaseFast) >>$work/log.txt 2>&1; then
    print "$label|$sha|BUILD|BUILD|did not compile" >> $work/rows.txt
    git -C $root worktree remove --force $dir >>$work/log.txt 2>&1 || true
    continue
  fi

  bin=$dir/engine/zig-out/bin/engine
  got=$($bin "$W" --temp 0 --max-new 32 ${=ids} 2>&1 \
          | grep -o "next token -> [0-9]*" | awk '{print $4}' | tr '\n' ' ')
  [[ "$got" == "$ref_ids" ]] && idcheck="ok" || idcheck="IDS DIFFER"
  print "  ids: $idcheck" | tee -a $work/log.txt

  for t in 1 12; do
    if [[ $t == 12 && $has_threads == 0 ]]; then
      eval "tps_$t=na"
      continue
    fi
    flags=(--temp 0 --max-new $N)
    [[ $has_threads == 1 ]] && flags+=(--threads $t)
    $bin "$W" $flags ${=ids} >/dev/null 2>&1   # warm the mapping, discarded
    typeset -a samples
    samples=()
    for r in {1..$RUNS}; do
      s=$(python3 -c 'import time;print(repr(time.time()))')
      $bin "$W" $flags ${=ids} >/dev/null 2>&1
      samples+=$(python3 -c "import time;print(f'{$N/(time.time()-$s):.1f}')")
    done
    m=$(median $samples)
    print "  $t thread(s): $samples -> median $m" | tee -a $work/log.txt
    eval "tps_$t=$m"
  done

  print "$label|$sha|$tps_1|$tps_12|$idcheck" >> $work/rows.txt
  git -C $root worktree remove --force $dir >>$work/log.txt 2>&1 || true
done

git -C $root worktree prune

python3 - "$work/rows.txt" "$out" <<'PY'
import sys
rows = [l.rstrip('\n').split('|') for l in open(sys.argv[1]) if l.strip()]
lines = ["| step | commit | 1 thread tok/s | 12 threads tok/s | gain vs previous (best column) | ids |",
         "| --- | --- | --- | --- | --- | --- |"]
prev1 = prev12 = None
for label, sha, t1, t12, ids in rows:
    def num(x):
        try: return float(x)
        except ValueError: return None
    n1, n12 = num(t1), num(t12)
    best = n12 if n12 is not None else n1
    prevbest = prev12 if prev12 is not None else prev1
    if prevbest and best:
        gain = f"{best/prevbest:.2f}x"
    else:
        gain = "baseline" if prevbest is None else "n/a"
    lines.append(f"| {label} | `{sha}` | {t1} | {t12} | {gain} | {ids} |")
    prev1, prev12 = n1, (n12 if n12 is not None else prev12)
open(sys.argv[2], 'w').write("\n".join(lines) + "\n")
print("\n".join(lines))
PY
