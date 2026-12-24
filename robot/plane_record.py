"""Records what the policy would see and what the programs command, one episode per stage of the assembly.

PlaneWorld.step() hands every action to before(), which stores the pictures, the state and the action, and may
return a slightly different action to carry out: now and then the hand is pushed off its path for a few steps
while it travels. The stored action stays the clean one, and the following steps show how to get back on course.

Written here: videos as mp4 and states/actions as npz. train/plane_to_lerobot.py turns that into the layout that
GR00T trains on.
"""
import json
import pathlib

import imageio
import numpy as np


def pausing(state, action):
    """The steps of an episode in which nothing happens: no motion is asked for, the gripper is asked for what it
    was asked before, and the fingers have come to rest. A policy that sees one moment at a time cannot tell such
    a pause from the moment after it, and learns from them to stand still (LIBERO's data has them taken out too)."""
    still = np.abs(action[:, :6]).max(1) < 1e-6
    same = np.r_[True, action[1:, 6] == action[:-1, 6]]
    width = state[:, 6] - state[:, 7]
    moving = np.abs(np.r_[np.diff(width), 0.0]) > 2e-4
    moving[-1] = moving[-2] if len(moving) > 1 else False
    return still & same & ~moving


def late_start(state, action):
    """The step at which an early demonstration should begin to count. In the first recordings a hand that
    started low rose to the travelling height before anything else, also when it was right above the part it was
    about to take, where it otherwise comes down. Seen one moment at a time the two cannot be told apart, and a
    policy trained on both hovers. The programs no longer do that (pick() in plane_programs.py); for recordings
    made before, the episode is taken to begin where that rise ends. 0 when there is nothing to leave out."""
    closes = np.flatnonzero((action[1:, 6] > 0) & (action[:-1, 6] < 0)) + 1
    taken = [c for c in closes if c + 30 < len(action) and state[c + 25, 6] - state[c + 25, 7] > 0.004]  # closed on something
    high = np.flatnonzero(state[:, 2] >= 0.27)
    if not taken or not len(high) or state[0, 2] >= 0.27 or high[0] >= taken[0]:
        return 0
    return int(high[0]) if np.linalg.norm(state[0, :2] - state[taken[0], :2]) < 0.10 else 0


def after_repairs(state, action):
    """The step at which a takeover episode of the first three rounds should begin to count. They were recorded
    with the repairs in them (an askew body carried to the table and laid flat, a wrong part put back, ...), all
    under the step's own sentence. The step itself begins after the last time the gripper let go of something
    before it took the part it then went on with. 0 when there was no such repair."""
    grip, width = action[:, 6], state[:, 6] - state[:, 7]
    closes = np.flatnonzero((grip[1:] > 0) & (grip[:-1] < 0)) + 1
    taken = [c for c in closes if c + 25 < len(grip) and width[c + 25] > 0.004 and grip[c + 25] > 0]  # closed on something
    opens = np.flatnonzero((grip[1:] < 0) & (grip[:-1] > 0)) + 1
    before = [o for o in opens if taken and o < taken[-1]]
    return int(before[-1]) if before else 0


BACK = "put the drill back in its stand"


def drill_way_back(state, action):
    """For an episode recorded when tightening a screw and putting the drill back were one step: the index at
    which the way back begins, so that the episode can be divided into the two steps of today. 0: the screw was
    tight already and all of it is the way back. len(action): there is no way back in it (a recording of today).
    The drill is being pressed on the screw where the hand rests for a second with the drill in it, low and away
    from where the drill is let go in the end; the way back begins when the hand is up again after that."""
    n = len(action)
    grip, width, z = action[:, 6], state[:, 6] - state[:, 7], state[:, 2]
    holding = (grip > 0) & (width > 0.02)
    opens = np.flatnonzero((grip[1:] < 0) & (grip[:-1] > 0)) + 1
    if not len(opens) or not holding[:opens[-1]].any():
        return n
    let_go = int(opens[-1])
    resting = holding & (np.abs(action[:, :6]).max(1) < 1e-6) & (z < 0.26) & (np.linalg.norm(state[:, :2] - state[let_go, :2], axis=1) > 0.08)
    resting[let_go:] = False
    run, pressed = 0, None
    for i, here in enumerate(resting):
        run = run + 1 if here else 0
        if run >= 18:
            pressed = i
    if pressed is None:
        return 0
    up = np.flatnonzero(z[pressed:let_go] >= 0.285)
    return int(pressed + up[0]) if len(up) else n


class Recorder:
    def __init__(self, folder, seed=0, push=0.04, size=256):
        self.folder = pathlib.Path(folder)
        (self.folder / "raw").mkdir(parents=True, exist_ok=True)
        self.rng, self.push, self.size = np.random.default_rng(seed), push, size
        self.count = len(list((self.folder / "raw").glob("*.npz")))
        self.rows = None

    def start(self, task, key, seed):
        self.meta = dict(task=task, key=key, seed=seed)
        self.rows = dict(state=[], action=[], image=[], wrist=[])
        self.left, self.offset = 0, np.zeros(3)

    def before(self, world, action):
        r = self.rows
        r["state"].append(world.state())
        r["action"].append(np.asarray(action, dtype=np.float32))
        r["image"].append(world.picture("agentview", self.size))
        r["wrist"].append(world.picture("wrist", self.size))
        out = np.array(action, dtype=float)
        if self.left > 0:
            self.left -= 1
            out[:3] = np.clip(out[:3] + self.offset, -1, 1)
        elif self.push and np.abs(out[:3]).max() > 0.95 and self.rng.random() < self.push:  # only while travelling
            self.left = int(self.rng.integers(3, 9))
            self.offset = np.clip(self.rng.normal(0, 0.6, 3), -1.2, 1.2)
        return out

    def stop(self, keep, **more):
        rows, self.rows = self.rows, None
        if not keep or not rows["action"]:
            return None
        name = "episode_%06d" % self.count
        self.count += 1
        for cam in ("image", "wrist"):
            w = imageio.get_writer(str(self.folder / "raw" / ("%s_%s.mp4" % (name, cam))), fps=20, codec="libx264", quality=9,
                                   macro_block_size=1, pixelformat="yuv420p")
            for f in rows[cam]:
                w.append_data(f)
            w.close()
        np.savez(self.folder / "raw" / (name + ".npz"), state=np.stack(rows["state"]), action=np.stack(rows["action"]),
                 meta=json.dumps(dict(self.meta, **more)))
        return name
