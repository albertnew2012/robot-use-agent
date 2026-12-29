"""03b - The proxy between Claude Code and Ollama, under the debugger.

Every time the agent thinks, Claude Code sends the whole conversation to the model. That request passes through
agent_proxy.py on port 11500, which tidies it and hands it to Ollama (Qwen 3.8) on port 11434:

    Claude Code (03c) -> THIS: proxy on port 11500 -> Ollama, port 11434 (Qwen 3.8)

So this is the place to see exactly what the model is given and what it answers. Breakpoints: see README.md.

Optional. If it does not run, ./run_agent_qwen.sh starts the proxy itself, without a debugger.
As in 03c, the model's thinking is switched off (THINK_CHARS=9000 for the usual behaviour).
A proxy left over from an earlier run holds the port; it is stopped here first.

In VS Code: Run and Debug, "03b - full pipeline - agent proxy". It stops on line 1 (press F5).
"""
import os
import pathlib
import runpy
import signal
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
PORT = 11500


def holder(port):
    """Process id of whoever listens on the port, or None."""
    out = subprocess.run(["ss", "-ltnpH", "sport = :%d" % port], capture_output=True, text=True).stdout
    return int(out.split("pid=")[1].split(",")[0]) if "pid=" in out else None


def main():
    pid = holder(PORT)
    if pid:
        command = pathlib.Path("/proc/%d/cmdline" % pid).read_bytes().replace(b"\0", b" ").decode()
        if "agent_proxy.py" not in command:
            raise SystemExit("port %d is taken by something that is not the proxy: %s" % (PORT, command))
        print("stopping the proxy of an earlier run (pid %d)" % pid, flush=True)
        os.kill(pid, signal.SIGTERM)
        while holder(PORT):
            time.sleep(0.2)
    os.environ.setdefault("THINK_CHARS", "0")  # read by agent_proxy.py when it starts
    sys.argv = ["agent_proxy.py", str(PORT)]
    runpy.run_path(str(ROOT / "agent_proxy.py"), run_name="__main__")  # serves until you stop it


if __name__ == "__main__":
    main()
