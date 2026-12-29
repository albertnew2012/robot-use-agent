"""03c - The agent of the full pipeline, with every step of its loop shown as it happens.

The agent is Claude Code running the loop (observe, reason, act, verify) with Qwen 3.8 deciding each step. This
script starts it exactly as a normal run does, with ./run_agent_qwen.sh:

    THIS -> ./run_agent_qwen.sh -> Claude Code -> proxy (03b), port 11500 -> Ollama (Qwen 3.8)
                                        |-> MCP server (03d) -> robot server (03a), port 8900

Claude Code is not a Python program, so it cannot be stepped through. What it does comes out as one JSON line per
message: what the model said, which tool it called with which arguments, what the tool answered. This script reads
those lines as they arrive. A breakpoint in show() therefore stops at every step of the agent's loop, with the whole
message in the variable `event`. (It stops this reader, not the agent: to freeze the robot, break in 03a.)

What it does:
  1. waits until the robot server (03a) answers, and checks that Ollama has the model.
  2. starts the agent. Under the debugger it gets hours instead of 10 minutes, tool calls may take as long as you
     sit on a breakpoint, and the MCP server is started through 03d so that a debugger can get in.
     The model's thinking before each step is switched off, which shortens the pauses between the steps to a
     few seconds (THINK_CHARS=9000 for the usual behaviour: up to 40 seconds of thinking a step).
  3. prints every step, and keeps the lines in runs/debug-agent-<time>.jsonl.
  4. when the agent ends: asks the simulator whether the task is solved, and makes the video.

In VS Code: Run and Debug, "03c - full pipeline - agent". It stops on line 1 (press F5).
Without a debugger:  ./study/full_pipeline/run.sh
"""
import ctypes
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
os.chdir(ROOT)

DEBUG = "debugpy" in sys.modules  # started from VS Code's debugger
ROBOT = "http://127.0.0.1:" + os.environ.get("ROBOT_PORT", "8900")
MODEL = os.environ.get("MODEL", "qwen3.8-agent:latest")  # the same default as ./run_agent_qwen.sh
PROMPT = "Do the task."  # what the agent is told; the task itself it reads with its get_task tool
LIMIT = 4 * 3600 if DEBUG else 600  # seconds the agent may run: a normal run is cut off after 10 minutes
MCP_DEBUG_PORT = 5679  # where VS Code's "03d" configuration waits for the MCP server
# Characters the model may think before each step, read by agent_proxy.py. The arm stands still while it thinks.
# 0: no thinking, it says one line and acts. 9000 (the proxy's own limit): up to 40 seconds a step. A low limit
# such as 1500 is not reliable: after a cut the model is asked again, and Ollama failed that once in three tries.
THINK_CHARS = os.environ.get("THINK_CHARS", "0")
PROXY_PORT = 11500


def short(value, n=400):
    text = " ".join(str(value).split())
    return text if len(text) <= n else text[:n] + " ..."


def ask_robot(method=None):
    """One request to the robot server: a tool by name, or without a name the simulator's own score."""
    data = json.dumps({"method": method, "args": {}}).encode() if method else None
    request = urllib.request.Request(ROBOT + ("" if method else "/eval"), data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=5) as answer:
        return json.load(answer)


def wait_for_robot():
    start, said = time.time(), 0
    while True:
        try:
            return ask_robot("status")
        except (OSError, ValueError):
            if time.time() - start > said:
                print("waiting for the robot server (03a) on %s ..." % ROBOT, flush=True)
                said += 20
            time.sleep(2)


def check_model():
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as answer:
            names = [m["name"] for m in json.load(answer)["models"]]
    except OSError as e:
        raise SystemExit("Ollama does not answer on port 11434: %s" % e)
    if MODEL not in names and MODEL + ":latest" not in names:
        raise SystemExit("Ollama has no model %s; it has: %s" % (MODEL, ", ".join(names)))


def fresh_proxy(port=PROXY_PORT):
    """Stops a proxy left by an earlier run, which keeps the thinking limit it was started with; run_agent_qwen.sh
    then starts one with ours. A proxy under the debugger (03b) has its own setting and stays."""
    out = subprocess.run(["ss", "-ltnpH", "sport = :%d" % port], capture_output=True, text=True).stdout
    if "pid=" not in out:
        return
    pid = int(out.split("pid=")[1].split(",")[0])
    command = pathlib.Path("/proc/%d/cmdline" % pid).read_bytes().replace(b"\0", b" ").decode()
    if "agent_proxy.py" in command and "03b_agent_proxy" not in command and "debugpy" not in command:
        print("stopping the proxy of an earlier run (pid %d); a new one starts with THINK_CHARS=%s" % (pid, THINK_CHARS), flush=True)
        os.kill(pid, signal.SIGTERM)
        while subprocess.run(["ss", "-ltnH", "sport = :%d" % port], capture_output=True, text=True).stdout.strip():
            time.sleep(0.2)


def start_agent(log_path):
    env = dict(os.environ, ROBOT_URL=ROBOT, LIMIT=str(LIMIT), THINK_CHARS=THINK_CHARS)
    if DEBUG:
        hours = str(LIMIT * 1000)  # milliseconds
        env.update(
            ROBOT_TIMEOUT=str(LIMIT),  # mcp_server.py: how long one tool call may take (normally 150 s)
            MCP_TOOL_TIMEOUT=hours,  # Claude Code: the same, on its side
            MCP_TIMEOUT=hours,  # Claude Code: how long the MCP server may take to start (it stops once in 03d)
            API_TIMEOUT_MS=hours,  # Claude Code: how long the model may take (you may sit on a breakpoint in 03b)
            MCP_CONFIG=str(ROOT / "study/full_pipeline/mcp.debug.json"),  # start the MCP server through 03d
            MCP_DEBUG_PORT=str(MCP_DEBUG_PORT),
            DEBUGPY_LIBS=str(pathlib.Path(sys.modules["debugpy"].__file__).resolve().parents[1]),
        )
    die_with_me = lambda: ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # also if the debugger is stopped hard
    errors = open(str(log_path).replace("runs/", "tmp/").replace(".jsonl", ".err"), "w")
    return subprocess.Popen(["./run_agent_qwen.sh", PROMPT], env=env, stdout=subprocess.PIPE, stderr=errors,
                            text=True, bufsize=1, preexec_fn=die_with_me)


calls = 0


def show(event):
    """One message between Claude Code and the model. A breakpoint on the first line stops at every step."""
    global calls
    kind = event.get("type")
    if kind == "system" and event.get("subtype") == "init":
        tools = [t.replace("mcp__robot__", "") for t in event.get("tools", [])]
        print("START    model %s, %d tools: %s" % (event.get("model"), len(tools), ", ".join(tools)), flush=True)
    elif kind in ("assistant", "user") and isinstance(event["message"].get("content"), list):
        for part in event["message"]["content"]:
            if part["type"] == "thinking" and part["thinking"].strip():
                print("  thinks ", short(part["thinking"], 600), flush=True)  # reason
            elif part["type"] == "text" and part["text"].strip():
                print("SAYS    ", short(part["text"], 1500), flush=True)
            elif part["type"] == "tool_use":  # act, or observe and verify: looking is a tool call too
                calls += 1
                print("CALL %-3d %s %s" % (calls, part["name"].replace("mcp__robot__", ""), json.dumps(part["input"])), flush=True)
            elif part["type"] == "tool_result":  # what came back from the robot server through the MCP server
                parts = part["content"] if isinstance(part["content"], list) else [{"type": "text", "text": part["content"]}]
                images = sum(p["type"] == "image" for p in parts)
                text = " | ".join(p["text"] for p in parts if p["type"] == "text" and not p["text"].startswith("camera:"))
                print("   got   ", short(text), "[%d images]" % images if images else "",
                      "ERROR" if part.get("is_error") else "", flush=True)
    elif kind == "result":
        print("END      %s, %d turns, %.0f s" % (event.get("subtype"), event.get("num_turns", 0),
                                                 event.get("duration_ms", 0) / 1000), flush=True)


def main():
    wait_for_robot()
    check_model()
    fresh_proxy()
    log_path = pathlib.Path("runs") / ("debug-agent-%s.jsonl" % time.strftime("%Y%m%d-%H%M%S"))
    start = time.time()
    agent = start_agent(log_path)
    print("agent started; its lines go to %s" % log_path, flush=True)
    with open(log_path, "w") as log:
        for line in agent.stdout:
            log.write(line)
            log.flush()
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "tool_progress" or event.get("subtype") == "thinking_tokens":
                continue  # Claude Code's notes that a tool or the model is still busy: they carry nothing to show
            show(event)
    code = agent.wait()
    print("agent ended after %d s, exit code %d (124 = out of time)" % (time.time() - start, code), flush=True)

    score = ask_robot()  # the simulator's own verdict: not something the agent can ask for
    verdict = ("SUCCESS" if score["success_now"] or score["success_ever"] and score["success_at_rest"]
               else "reached at some point, not at the end" if score["success_ever"] else "not solved")
    print("simulator: %s   %s" % (verdict, json.dumps(score)), flush=True)
    video = str(log_path).replace(".jsonl", ".mp4")
    made = subprocess.run([".venv/bin/python", "make_run_video.py", str(log_path), score["log"], video,
                           "Simulator's verdict: %s" % verdict], capture_output=True, text=True)
    print("video: %s" % (video if made.returncode == 0 else "not made: " + made.stderr[-300:]), flush=True)


if __name__ == "__main__":
    main()
