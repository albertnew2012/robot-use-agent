"""01a - Take the pictures: two looks at the same table, saved to disk, so that 01b to 01d need no simulator.

    look A: the scene as it starts (both cans standing)
    look B: the same scene after one can has been tipped over (as GR00T knocked it over in runs/H1-g-t0-e17.mp4)

This is the only step that touches the simulator. What it saves is what a real cell would give: for each of four fixed
cameras a colour picture, a depth picture (metres along the viewing direction) and the camera's calibration (focal
length in pixels, position, orientation). The simulator's own knowledge of the can is written to a separate file,
truth.json, which only 01d opens, at the very end, to compare.

    ./study/lying_can/run.sh 01a        (needs LIBERO: Python 3.8 from openpi-pytorch, see run.sh)
"""
import json
import os
import sys

import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")  # no matplotlib windows: its window backend is broken in this Python 3.8
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "robot"))
import perception  # noqa: E402   only for aim_cameras: where the three extra cameras hang
from libero_world import DUMMY, LiberoWorld  # noqa: E402

OUT = os.path.join(HERE, "..", "..", "data", "lying_can")
SIZE = 1024  # pixels, as in robot/perception.py
CAN = "tomato_sauce_1"  # the one that gets tipped over
LYING_AT = (0.03, -0.02)  # where the fallen can lay in the recorded run (x, y in metres)


def take_pictures(sim):
    """For each camera: colour, depth in metres, focal length in pixels, position, orientation (camera to world)."""
    look = {}
    for name in perception.CAMERAS:
        rgb, depth = sim.render(camera_name=name, width=SIZE, height=SIZE, depth=True)
        rgb, depth = rgb[::-1], depth[::-1]  # OpenGL pictures come upside down
        # MuJoCo's depth buffer runs from 0 (near plane) to 1 (far plane); this turns it into metres.
        near, far = (v * sim.model.stat.extent for v in (sim.model.vis.map.znear, sim.model.vis.map.zfar))
        metres = near / (1 - depth * (1 - near / far))
        i = sim.model.camera_name2id(name)
        look[name + "_rgb"] = np.ascontiguousarray(rgb)
        look[name + "_depth"] = metres.astype(np.float32)
        look[name + "_focal"] = 0.5 * SIZE / np.tan(np.radians(sim.model.cam_fovy[i]) / 2)
        look[name + "_position"] = sim.data.cam_xpos[i].copy()
        look[name + "_rotation"] = sim.data.cam_xmat[i].reshape(3, 3).copy()
    return look


def truth(world):
    """What the simulator knows. Not used by the pipeline, only shown next to its answer at the end."""
    out = {}
    for name in world.names():
        if "soup" in name or "sauce" in name:
            out[name] = dict(position=np.array(world.obs[name + "_pos"]).round(3).tolist(),
                             leans_degrees=round(float(np.degrees(world.lean(name)[1])), 1))
    return out


def tip_over(world, name, x, y):
    """Lay an object on its side at x, y and let it come to rest."""
    sim = world.env.sim
    joint = [j for j in sim.model.joint_names if j.startswith(name)][0]
    start = sim.model.get_joint_qpos_addr(joint)[0]
    pose = sim.data.qpos[start:start + 7].copy()  # x, y, z, then the orientation as w, x, y, z
    w, qx, qy, qz = pose[3:]
    # A quarter turn about the world's x axis, applied on top of how it stands now.
    s = np.sqrt(0.5)
    turn = np.array([s, s, 0.0, 0.0])  # w, x, y, z
    a, b = turn, np.array([w, qx, qy, qz])
    pose[3:] = [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]]
    pose[:2] = x, y
    sim.data.qpos[start:start + 7] = pose
    sim.data.qvel[:] = 0
    sim.forward()
    for _ in range(60):  # three seconds: it drops a little and may roll
        world.step(DUMMY)


def main():
    os.makedirs(OUT, exist_ok=True)
    # The case of the video: LIBERO's long task 0, episode 17 ("put both the alphabet soup and the tomato sauce in the basket").
    world = LiberoWorld("libero_10", 0, 17, resets=1)
    z = world.start_position[2]
    perception.aim_cameras(world.env.sim, np.array([-0.08, 0.0, z - 0.25]))
    # Only what lies inside this box counts as "on the table within the robot's reach" (robot/camera_world.py).
    box = dict(low=[-0.5, -0.45, z - 0.35], high=[0.4, 0.45, z + 0.1])

    np.savez_compressed(os.path.join(OUT, "look_a.npz"), **take_pictures(world.env.sim))
    known = {"task": world.task, "box": box, "look_a": truth(world)}
    tip_over(world, CAN, *LYING_AT)
    np.savez_compressed(os.path.join(OUT, "look_b.npz"), **take_pictures(world.env.sim))
    known["look_b"] = truth(world)
    json.dump({"box": box, "task": world.task}, open(os.path.join(OUT, "setup.json"), "w"), indent=1)
    json.dump(known, open(os.path.join(OUT, "truth.json"), "w"), indent=1)
    print("task:", world.task)
    print("saved look_a.npz and look_b.npz to", os.path.normpath(OUT))
    print("simulator, look A:", known["look_a"])
    print("simulator, look B:", known["look_b"])


if __name__ == "__main__":
    main()
