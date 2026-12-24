#!/usr/bin/env bash
# Several layouts of the toy airplane with the agent, one after the other.
#   ./run_plane_batch.sh FIRST LAST [PREFIX]     e.g. ./run_plane_batch.sh 5100 5120 agent   ->  runs/agent-5100.* ...
# Needs what run_plane_case.sh needs. A layout that already has its runs/PREFIX-SEED.txt is skipped, so a batch
# that was stopped can be started again.
cd "$(dirname "$0")"
FIRST=$1; LAST=$2; PREFIX=${3:-agent}
for SEED in $(seq "$FIRST" $((LAST - 1))); do
  [ -f "runs/$PREFIX-$SEED.txt" ] && continue
  LIMIT=${LIMIT:-1500} ./run_plane_case.sh "$SEED" "$PREFIX-$SEED" | tail -1
  head -1 "runs/$PREFIX-$SEED.txt"
done
python3 eval/plane_table.py "$PREFIX-*"
