"""03a - The robot server of the full pipeline, under the debugger.

This is the lower half of the pipeline in one process: the LIBERO simulator, the client of the policy, the camera
world (SAM 3 outlines plus depth), cuRobo, and the tools and programs the agent calls. It is robot/robot_server.py,
started with the arguments of the run in runs/H1-g-t0-e17.mp4:

    agent (03c) -> MCP server (03d) -> THIS: robot server on port 8900 -> simulator
                                             |-> policy server (GR00T N1.7), port 8005
                                             |-> SAM 3 server, port 8020
                                             |-> cuRobo server, port 8030

What it does:
  1. starts the three servers on the right and the live view unless they already run
     (study/full_pipeline/helpers.sh start). The live view is a web page with the cameras: http://127.0.0.1:8910
  2. calls robot_server.main(): builds the scene, then waits for tool calls on port 8900 until you stop it.
     Nothing moves before the agent (03c) calls a tool.

In VS Code: Run and Debug, "03a - full pipeline - robot server". It stops on line 1 (press F5).
Where to put breakpoints: study/full_pipeline/README.md.
Without a debugger:  ./study/full_pipeline/run.sh

Needs LIBERO (Python 3.8 from openpi-pytorch, as ./run_libero.sh uses it), Isaac-GR00T, and the repo's .venv for SAM 3 and cuRobo.
"""
import os
import pathlib
import socket
import subprocess
import sys
import threading
import time

os.environ.pop("CUDA_VISIBLE_DEVICES", None)  # robosuite's EGL code cannot parse GPU UUIDs
# The simulator's libraries import matplotlib. A debugger that pauses then asks matplotlib for its window backend,
# which is broken in this Python 3.8 ("module '_tkinter' has no attribute '__file__'"). No windows are needed.
os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = pathlib.Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "robot"))

PORT = os.environ.get("ROBOT_PORT", "8900")
ARGS = [
    "--case", "g-t0-e17", "--cases", "eval/cases_groot.json",  # a recorded failure of GR00T N1.7: the two cans and the basket
    "--policy", "groot", "--policy-port", "8005",  # the policy the agent starts with wam_act
    "--cameras",  # objects are found with SAM 3 and depth, not read from the simulator
    "--curobo",  # long moves are planned by cuRobo
    "--port", PORT,
]

VIEW = "live view: http://127.0.0.1:8910  (in VS Code: Ctrl+Shift+P, Simple Browser: Show)"


def say_view_again():
    """The address once more as the last line, below the warnings the simulator prints while the scene is built."""
    while True:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", int(PORT))) == 0:  # the robot server answers: its own last line is out
                break
        time.sleep(1)
    time.sleep(0.5)
    print(VIEW, flush=True)


def main():
    with socket.socket() as s:  # better to find out now than after the scene is built
        if s.connect_ex(("127.0.0.1", int(PORT))) == 0:
            raise SystemExit("port %s is taken: another robot server is running. Stop it first." % PORT)
    subprocess.run(["study/full_pipeline/helpers.sh", "start"], check=True)
    print(VIEW, flush=True)
    threading.Thread(target=say_view_again, daemon=True).start()

    import robot_server

    sys.argv = ["robot_server.py"] + ARGS
    robot_server.main()  # F11 steps in. It prints "robot server on http://127.0.0.1:8900" when the scene stands.


if __name__ == "__main__":
    main()
