#!/usr/bin/env bash
# One layout of the toy airplane with the agent: new layout, agent, score, video.
#   ./run_plane_case.sh SEED [TAG]     writes runs/TAG.jsonl, runs/TAG.txt and runs/TAG.mp4
#   AGENT_DIR=agent_plane_pictures ./run_plane_case.sh SEED TAG     the agent without the scene description (server: --no-oracle)
# Needs ./run_plane.sh running on PORT (8900), the policy server it points to, and Ollama.
cd "$(dirname "$0")"
SEED=$1; TAG=${2:-plane-$1-$(date +%H%M%S)}; PORT=${PORT:-8900}; mkdir -p tmp runs
post() { curl -s -H 'Content-Type: application/json' -d "$1" "localhost:$PORT"; }
post "{\"method\":\"reset\",\"args\":{\"seed\":$SEED,\"run\":\"$TAG.frames\"}}" > /dev/null
START=$(date +%s)
AGENT_DIR=${AGENT_DIR:-agent_plane} LIMIT=${LIMIT:-1200} ROBOT_URL=http://127.0.0.1:$PORT ./run_agent_qwen.sh > "runs/$TAG.jsonl" 2> "tmp/$TAG.err"; CODE=$?
SECS=$(( $(date +%s) - START )); post '{"method":"stop_wam","args":{}}' > /dev/null
SCORE=$(curl -s "localhost:$PORT/eval"); SCENE=$(post '{"method":"scene","args":{}}')
{ echo "layout $SEED, $SECS s, agent exit $CODE (124 = out of time)"; echo "$SCORE"; echo "$SCENE"; echo
  python3 read_agent_log.py "runs/$TAG.jsonl"; } > "runs/$TAG.txt"
python3 -c 'import json,sys; s=json.loads(sys.argv[1]); print("ASSEMBLED" if s["success_now"] else "not assembled: %d of 8 steps hold" % sum(s["stages"].values()))' "$SCORE" | tee "tmp/$TAG.verdict"
.venv/bin/python make_run_video.py "runs/$TAG.jsonl" "runs/$TAG.frames" "runs/$TAG.mp4" "Simulator's verdict: $(cat "tmp/$TAG.verdict") ($SECS s)"
