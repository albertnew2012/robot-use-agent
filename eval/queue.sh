#!/usr/bin/env bash
# Runs the agent on a list of cases, one after another. Lines of the list: CASE TAG [extra robot_server arguments].
# Add lines while it runs. Ends at a line "stop".      eval/queue.sh LIST
cd "$(dirname "$0")/.."; LIST=$1; N=1
while true; do
  LINE=$(sed -n "${N}p" "$LIST"); [ -z "$LINE" ] && { sleep 3; continue; }
  read -r CASE TAG ARGS <<< "$LINE"; [ "$CASE" = stop ] && break
  [ -f "runs/$TAG.txt" ] || SIM_ARGS="$ARGS" ./run_case.sh "$CASE" "$TAG" > "tmp/$TAG.out" 2>&1
  N=$((N + 1))
done
