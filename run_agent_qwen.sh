#!/usr/bin/env bash
# The live agent with a local Ollama model instead of Claude: Claude Code is only the harness here, and every
# model call goes to Ollama on this machine. It gets the robot tools and the recover skill, nothing else.
#   ./run_agent_qwen.sh ["prompt"]        MODEL=... picks another Ollama model, LIMIT=... the seconds allowed (600)
# MCP_CONFIG=... starts the robot tools from another file than .mcp.json (study/full_pipeline does, for its debugger).
set -e
cd "$(dirname "$0")/${AGENT_DIR:-agent}"   # AGENT_DIR=agent_plane for the toy airplane
MODEL="${MODEL:-qwen3.8-agent:latest}"
# Through agent_proxy.py, which keeps the model's cache usable; without it every step rereads the whole conversation.
(exec 3<>/dev/tcp/127.0.0.1/11500) 2>/dev/null || { nohup python3 ../agent_proxy.py > /dev/null 2>&1 & sleep 1; }
export ANTHROPIC_BASE_URL=http://localhost:11500 ANTHROPIC_AUTH_TOKEN=ollama ANTHROPIC_API_KEY=
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$MODEL" ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL" ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 MAX_THINKING_TOKENS=0   # ask for as little thinking as possible
# Without this the harness adds the index of your own Claude Code notes for this repo to the agent's instructions
# (seen: "10 min cap, one run first ..."), which are no business of the agent's.
export CLAUDE_CODE_DISABLE_AUTO_MEMORY=1
exec timeout "${LIMIT:-600}" claude -p "${1:-Do the task.}" --model "$MODEL" --effort low --tools Skill --allowedTools "mcp__robot Skill" \
  --mcp-config "${MCP_CONFIG:-.mcp.json}" --strict-mcp-config --setting-sources project --output-format stream-json --verbose < /dev/null
