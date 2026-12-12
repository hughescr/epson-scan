#!/bin/zsh
# Timing comparison on the synthetic letter blocks, in interleaved rounds:
# every configuration runs once per round, engine and mlx-vlm back to back,
# so load from other GPU users hits all of them alike. Summarise by minimum
# per label over rounds. Prints numbers only.
#
# Usage: bench_rounds.sh S ROUNDS [OLD_BENCH]
#   S          scratch dir with letterdump/ (dump_reference.py of the blocks
#              from render_letter.sh) and venv/ (mlx-vlm)
#   OLD_BENCH  optional `bench` binary of an earlier build ("before")
# Run outside any sandbox (Metal, MLX).
set -u
S=$1
ROUNDS=$2
OLD=${3:-}
E=${0:A:h:h}
NEW=$E/target/release/bench
R=$E/target/release/paddle-read
PY=$S/venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
FILES=($(jq -r '.inputs[] | "\(.image)@\(.tokens|length)"' $S/letterdump/index.json))
IMGS=($(jq -r '.inputs[] | .image' $S/letterdump/index.json))
imgargs() { for k in $(seq $1); do for i in $IMGS; do print -- --image; print -- $i; done; done }
b() { l=$1; bin=$2; shift 2
  $bin refs $S/letterdump --reps 1 "$@" | awk -v l="$l" '/vision\+projector GPU/{print l, "vision", $4} /text prefill GPU/{print l, "prefill", $5} /text decode GPU/{print l, "decode", $5} /total wall/{print l, "total", $5}'; }
p() { l=$1; shift
  $R --quiet "$@" $FILES 2>&1 | awk -v l="$l" '/^wall/{print l, "wall", $2; print l, "vision_gpu", $12; print l, "vision_wait", $16; print l, "prefill", $20; print l, "decode", $24} /crops in/{print l, "batches", $4}'; }
m() { l=$1; n=$2
  $PY $E/ref/bench_mlx.py generate ${(f)"$(imgargs $n)"} --reps 1 2>&1 | awk -v l="$l" '/generate total/{print l, "wall", $(NF-4)}'; }
for r in $(seq $ROUNDS); do
  echo "# round $r $(date +%T)"
  for pg in 1 4; do
    [ -n "$OLD" ] && b old_p$pg $OLD --pages $pg
    b new_p$pg $NEW --pages $pg
    b new_serial_unfused_p$pg $NEW --pages $pg --serial --unfused
  done
  p read16_b48_nooverlap --repeat 16 --max-batch 48 --no-overlap
  p read16_b48_overlap --repeat 16 --max-batch 48
  p read1 --repeat 1; m mlx1 1
  p read4 --repeat 4; m mlx4 4
  p read16 --repeat 16; m mlx16 16
done
echo "# done $(date +%T)"
