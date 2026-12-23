"""Print what an agent run said and did, from the stream-json log of run_agent_qwen.sh.

    python3 read_agent_log.py runs/agent-....jsonl [--thinking]
"""
import json
import sys


def short(value, n=400):
    text = " ".join(str(value).split())
    return text if len(text) <= n else text[:n] + " ..."


turn = 0
for line in open(sys.argv[1]):
    try:
        e = json.loads(line)
    except ValueError:
        continue
    if e.get("type") == "system" and e.get("subtype") == "init":
        print("MODEL", e.get("model"), "| tools", ", ".join(t.replace("mcp__robot__", "") for t in e.get("tools", [])))
    elif e.get("type") in ("assistant", "user") and isinstance(e["message"].get("content"), list):
        for c in e["message"]["content"]:
            if c["type"] == "thinking" and "--thinking" in sys.argv:
                print("  (thinks)", short(c["thinking"], 1500))
            elif c["type"] == "text" and c["text"].strip():
                print("SAYS   ", short(c["text"], 1500))
            elif c["type"] == "tool_use":
                turn += 1
                print("CALL %-3d %s %s" % (turn, c["name"].replace("mcp__robot__", ""), json.dumps(c["input"])))
            elif c["type"] == "tool_result":
                parts = c["content"] if isinstance(c["content"], list) else [{"type": "text", "text": c["content"]}]
                images = sum(p["type"] == "image" for p in parts)
                text = " | ".join(p["text"] for p in parts if p["type"] == "text" and not p["text"].startswith("camera:"))
                print("   got   ", short(text), "[%d images]" % images if images else "", "ERROR" if c.get("is_error") else "")
    elif e.get("type") == "result":
        print("END     %s, %d turns, %.0f s" % (e.get("subtype"), e.get("num_turns", 0), e.get("duration_ms", 0) / 1000))
