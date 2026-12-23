#!/usr/bin/env bash
# The live agent with a local Ollama model instead of Claude: Claude Code is only the harness here, and every
# model call goes to Ollama on this machine. It gets the robot tools and the recover skill, nothing else.
#   ./run_agent_qwen.sh ["prompt"]        MODEL=... picks another Ollama model, LIMIT=... the seconds allowed (600)
set -e
cd "$(dirname "$0")/agent"
MODEL="${MODEL:-qwen3.8-agent}"
export ANTHROPIC_BASE_URL=http://localhost:11434 ANTHROPIC_AUTH_TOKEN=ollama ANTHROPIC_API_KEY=
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$MODEL" ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL" ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 MAX_THINKING_TOKENS=0   # ask for as little thinking as possible
exec timeout "${LIMIT:-600}" claude -p "${1:-Do the task.}" --model "$MODEL" --effort low --tools Skill --allowedTools "mcp__robot Skill" \
  --mcp-config .mcp.json --strict-mcp-config --setting-sources project --output-format stream-json --verbose < /dev/null
