#!/usr/bin/env bash
# Records demonstrations with several simulators at once.
#   train/record_all.sh FIRST_SEED LAYOUTS_PER_WORKER WORKERS [OUT]     e.g. train/record_all.sh 1000 40 4
cd "$(dirname "$0")/.."
FIRST=${1:-1000}; EACH=${2:-40}; WORKERS=${3:-4}; OUT=${4:-data/plane}
mkdir -p "$OUT"
for i in $(seq 0 $((WORKERS - 1))); do
  A=$((FIRST + i * EACH)); B=$((A + EACH))
  OMNI_KIT_ACCEPT_EULA=YES nohup ~/isaaclab-env/bin/python train/record_plane_demos.py --seeds $A:$B --out "$OUT/w$A" \
    > "$OUT/w$A.log" 2>&1 &
  echo "worker $i: seeds $A to $((B - 1)), pid $!"
  sleep 100  # one at a time: Isaac Sim takes every processor core while it starts
done
wait
echo "ALL WORKERS DONE"
