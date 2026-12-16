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

# step label, commit, whether --threads exists, extra flags
# fields are |-separated: labels contain colons
steps=(
  "kv cache, 1 scalar accumulator|34f9ae8|0|"
  "matmulT: 4 x @Vector(4, f32)|3d1cce9|0|"
  "thread pool, matmulT by column|cbf050d|1|"
  "matmul split by j|3690406|1|"
  "matmul split by k at decode|4d62836|1|"
  "gelu as x*sigmoid, @exp|2420a76|1|"
  "expVec, hand written exp|d204478|1|"
  "q8_0 weights, one input at a time|42226d7|1|--quant"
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
  parts=("${(@s:|:)entry}")
  label=$parts[1]
  sha=$parts[2]
  has_threads=$parts[3]
  extra=(${=parts[4]}) # --quant, or nothing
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
  got=$($bin "$W" --temp 0 --max-new 32 $extra ${=ids} 2>&1 \
          | grep -o "next token -> [0-9]*" | awk '{print $4}' | tr '\n' ' ')
  if [[ "$got" == "$ref_ids" ]]; then
    idcheck="ok"
  elif (( $#extra )); then
    # q8 changes the weights, so it changes near ties. the gate measures that,
    # not this: 159 of 183 teacher forced ids agree and perplexity moves 1.7%
    idcheck="q8"
  else
    idcheck="IDS DIFFER"
  fi
  print "  ids: $idcheck" | tee -a $work/log.txt

  for t in 1 12; do
    if [[ $t == 12 && $has_threads == 0 ]]; then
      eval "tps_$t=na"
      continue
    fi
    flags=(--temp 0 --max-new $N $extra)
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
import pathlib, sys

rows = [l.rstrip("\n").split("|") for l in open(sys.argv[1]) if l.strip()]
out = pathlib.Path(sys.argv[2])
doc = out.read_text().splitlines() if out.exists() else []

# the 3 thread column is not measured here any more, so carry it forward by sha
old3 = {}
for line in doc:
    if line.startswith("|") and line.count("|") >= 8:
        c = [x.strip() for x in line.strip("|").split("|")]
        old3[c[1].strip("`")] = c[3].strip("`")

def num(x):
    try:
        return float(x.strip("*`"))
    except ValueError:
        return None

lines = ["| step | commit | 1 thread | 3 threads | 12 threads | best | gain vs previous | ids |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
prev = None
for label, sha, t1, t12, ids in rows:
    t3 = old3.get(sha, "na")
    cand = [v for v in (num(t1), num(t3), num(t12)) if v is not None]
    best = max(cand) if cand else None
    gain = "baseline" if prev is None else (f"**{best/prev:.2f}x**" if best and prev else "na")
    lines.append(f"| {label} | `{sha}` | `{t1}` | `{t3}` | `{t12}` | **{best if best else 'na'}** | {gain} | {ids} |")
    if best:
        prev = best

# splice into the document, keeping every line that is not the table
first = next((i for i, l in enumerate(doc) if l.startswith("| step |")), None)
if first is None:
    out.write_text("\n".join(lines) + "\n")
else:
    last = first
    while last + 1 < len(doc) and doc[last + 1].startswith("|"):
        last += 1
    out.write_text("\n".join(doc[:first] + lines + doc[last + 1:]) + "\n")
print("\n".join(lines))
PY
