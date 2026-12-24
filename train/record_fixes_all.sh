#!/usr/bin/env bash
# Records takeover demonstrations (train/record_plane_fixes.py) with several simulators at once.
#   train/record_fixes_all.sh FIRST_SEED LAYOUTS_PER_WORKER WORKERS OUT POLICY [more arguments for the recorder]
#   e.g. train/record_fixes_all.sh 3000 30 4 data/plane_fix1 small:checkpoints/small_v1n/policy.pt
#        train/record_fixes_all.sh 3900 30 2 data/plane_fix4 small:FILE --only tail_tight,tail_drill,wing_tight,wing_drill
cd "$(dirname "$0")/.."
FIRST=${1:-3000}; EACH=${2:-30}; WORKERS=${3:-4}; OUT=${4:-data/plane_fix}; POLICY=${5:-groot}
mkdir -p "$OUT"
for i in $(seq 0 $((WORKERS - 1))); do
  A=$((FIRST + i * EACH)); B=$((A + EACH))
  OMNI_KIT_ACCEPT_EULA=YES nohup ~/isaaclab-env/bin/python train/record_plane_fixes.py --seeds $A:$B --out "$OUT/w$A" \
    --policy "$POLICY" "${@:6}" > "$OUT/w$A.log" 2>&1 &
  echo "worker $i: seeds $A to $((B - 1)), pid $!"
  sleep 100  # one at a time: Isaac Sim takes every processor core while it starts
done
wait
echo "ALL WORKERS DONE"
