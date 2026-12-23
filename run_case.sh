#!/usr/bin/env bash
# One recorded failure from start to finish: fresh simulator, agent, score, video.
#   ./run_case.sh CASE [TAG]     writes runs/TAG.jsonl, runs/TAG.txt and runs/TAG.mp4 (TAG defaults to CASE-time)
# Needs the policy server on port 8000 (see README) and Ollama.
cd "$(dirname "$0")"
CASE=$1; TAG=${2:-$1-$(date +%H%M%S)}; PORT=${PORT:-8900}; mkdir -p tmp runs
SIM=$(ss -ltnp | grep ":$PORT " | grep -oP 'pid=\K\d+' | head -1)
[ -n "$SIM" ] && grep -qa robot_server.py "/proc/$SIM/cmdline" && kill "$SIM" && sleep 1
./run_libero.sh --case "$CASE" --port "$PORT" $SIM_ARGS > "tmp/$TAG.sim.log" 2>&1 & SIM=$!
for _ in $(seq 60); do grep -q "robot server on" "tmp/$TAG.sim.log" && break; sleep 1; done
START=$(date +%s)
ROBOT_URL=http://127.0.0.1:$PORT ./run_agent_qwen.sh > "runs/$TAG.jsonl" 2> "tmp/$TAG.err"; CODE=$?
SECS=$(( $(date +%s) - START )); SCORE=$(curl -s "localhost:$PORT/eval")
SCENE=$(curl -s -H 'Content-Type: application/json' -d '{"method":"scene","args":{}}' "localhost:$PORT")
RUN=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["log"])' "$SCORE")
{ echo "case $CASE, $SECS s, agent exit $CODE (124 = out of time)"; echo "$SCORE"; echo "$SCENE"; echo
  python3 read_agent_log.py "runs/$TAG.jsonl"; } > "runs/$TAG.txt"
python3 -c 'import json,sys; s=json.loads(sys.argv[1]); print("SUCCESS" if s["success_now"] or s["success_ever"] and s["success_at_rest"] else "reached at some point, not at the end" if s["success_ever"] else "not solved")' "$SCORE" | tee "tmp/$TAG.verdict"
.venv/bin/python make_run_video.py "runs/$TAG.jsonl" "$RUN" "runs/$TAG.mp4" "Simulator's verdict: $(cat "tmp/$TAG.verdict") ($SECS s)"
kill $SIM 2>/dev/null
