"""02a - Step through cap_pick_and_place in the debugger, in camera mode, on the scene of runs/H1-g-t0-e17.mp4.

Everything runs in this one process, so the debugger can follow the program into robot/cap_programs.py and from
there into the camera world (robot/camera_world.py, robot/perception.py). What this script does before it stops:

  1. starts the two helpers the program asks for, unless they already run: the SAM 3 server (outlines, port 8020)
     and the cuRobo server (planned paths, port 8030). Helpers it started end with it.
  2. builds the LIBERO scene of that run (long task 0, episode 17) in camera mode, with the same robot object
     that robot/robot_server.py makes.
  3. first look, with the words the agent used in the run: basket, can, box, bottle. Things get their names here,
     and are taken to stand upright as they are now.
  4. stages the moment of the call: one can is put into the basket (the policy had done that), the other is laid
     on its side on the table (the policy had knocked it over). Then a second look.
  5. STOPS on the line that calls cap_programs.pick_and_place(robot, <the lying can>, <the basket>).

In VS Code: Run and Debug, "02a - pick and place - stop at cap_pick_and_place". It first stops on line 1 (press F5),
then about a minute later on the call (press F11 to step into it). Without a debugger it simply runs through:

    ./study/pick_and_place/run.sh

Needs LIBERO (Python 3.8 from openpi-pytorch, as ./run_libero.sh uses it), and the repo's .venv for SAM 3 and cuRobo.
"""
import atexit
import ctypes
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import time

os.environ.pop("CUDA_VISIBLE_DEVICES", None)  # robosuite's EGL code cannot parse GPU UUIDs
# The simulator's libraries import matplotlib. A debugger that pauses then asks matplotlib for its window backend,
# which is broken in this Python 3.8 ("module '_tkinter' has no attribute '__file__'"). No windows are needed.
os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = pathlib.Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "robot"))

import numpy as np  # noqa: E402

LYING_AT = (0.03, -0.02)  # where the fallen can lay in the recorded run (x, y in metres)
WORDS = ["basket", "can", "box", "bottle"]  # what the agent asked the cameras for in that run


# ---- 1. the helpers ----
def listening(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_helper(name, python, script, port, gpu="1"):
    """Start a helper server unless one already listens on its port, and wait until it answers."""
    if listening(port):
        print("%s: already running on port %d" % (name, port), flush=True)
        return
    log = open(ROOT / "tmp" / ("debug_%s.log" % name), "w")
    die_with_me = lambda: ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # also if the debugger is stopped hard
    p = subprocess.Popen([str(ROOT / python), str(ROOT / script)], stdout=log, stderr=subprocess.STDOUT,
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu), preexec_fn=die_with_me)
    atexit.register(p.terminate)
    start = time.time()
    while not listening(port):
        if p.poll() is not None:
            raise SystemExit("%s did not start: see tmp/debug_%s.log" % (name, name))
        time.sleep(1)
    print("%s: started on port %d after %.0f s" % (name, port, time.time() - start), flush=True)


# ---- 4. staging: done to the simulator directly, as a hand would do it on a real table ----
def put(world, name, x, y, z, lying=False):
    """Set an object down at x, y, z, upright or on its side, and let it come to rest."""
    from libero_world import DUMMY

    sim = world.env.sim
    joint = [j for j in sim.model.joint_names if j.startswith(name)][0]
    start = sim.model.get_joint_qpos_addr(joint)[0]
    upright = world.start_obs[name + "_quat"][[3, 0, 1, 2]]  # as it stood at the start; MuJoCo wants w, x, y, z
    if lying:  # a quarter turn about the room's x axis, on top of that
        s = np.sqrt(0.5)
        a, b = np.array([s, s, 0.0, 0.0]), upright
        upright = np.array([a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]])
    sim.data.qpos[start:start + 7] = [x, y, z, *upright]
    sim.data.qvel[:] = 0
    sim.forward()
    for _ in range(60):  # three seconds
        world.step(DUMMY)


def main():
    (ROOT / "tmp").mkdir(exist_ok=True)
    start_helper("sam3", ".venv/bin/python", "robot/sam3_server.py", 8020)
    start_helper("curobo", ".venv/bin/python", "robot/curobo_server.py", 8030)

    # ---- 2. the scene, in camera mode, with the robot object of the server ----
    import cap_programs
    import robot_server
    from camera_world import CameraWorld

    run_dir = ROOT / "runs" / ("debug-pick-" + time.strftime("%Y%m%d-%H%M%S"))
    run_dir.mkdir(parents=True)
    robot = robot_server.Robot(lambda: CameraWorld("libero_10", 0, 17, 1), CameraWorld.hz, run_dir, curobo=True)
    robot.ready.wait()
    if robot.error:
        raise SystemExit("could not start the world: " + robot.error)
    world = robot.world  # the camera world; world.truth is the simulator behind it, used here only for staging and scoring
    print("task:", world.task, flush=True)

    # ---- 3. first look ----
    found = robot.look(WORDS)["found"]
    print("first look:", json.dumps(found), flush=True)

    # ---- 4. the moment of the call ----
    truth = world.truth
    basket, sauce = (np.array(truth.obs[n + "_pos"]) for n in ("basket_1", "tomato_sauce_1"))
    robot._on_sim(lambda: put(truth, "alphabet_soup_1", basket[0], basket[1], basket[2] + 0.10))
    robot._on_sim(lambda: put(truth, "tomato_sauce_1", LYING_AT[0], LYING_AT[1], sauce[2], lying=True))
    robot._on_sim(world.look)
    scene = robot.scene()["objects"]
    for name, thing in sorted(scene.items()):
        print("   %-12s at %s, leans %2d degrees, on or in: %s" % (
            name, thing["position"], thing["leans_degrees"], ", ".join(thing["on_or_in"])), flush=True)
    lying = max((n for n in scene if n.startswith("can")), key=lambda n: scene[n]["leans_degrees"])
    target = [n for n in scene if n.startswith("basket")][0]
    print("calling cap_pick_and_place(%s, %s)" % (lying, target), flush=True)

    # ---- 5. the call ----
    if "debugpy" in sys.modules:
        sys.modules["debugpy"].breakpoint()  # the debugger stops on the next line: F11 steps into the program
    result = cap_programs.pick_and_place(robot, lying, target)

    print(json.dumps(result, indent=1), flush=True)
    print("simulator: task solved now: %s; as the scene stands: %s" % (
        robot._on_sim(world.success), robot._on_sim(world.at_rest)), flush=True)
    print("log and frames of this run:", run_dir.relative_to(ROOT), flush=True)
    os._exit(0)  # the simulator's own shutdown ends in a harmless EGL error; leave without it (helpers end with us)


if __name__ == "__main__":
    main()
