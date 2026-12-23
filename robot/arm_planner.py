"""Collision-free arm paths from the cuRobo server, in the simulator's world frame. Python 3.8.

Obstacles are whatever the world knows: measured points from the depth cameras, or the simulator's shapes. They are
turned into boxes that stand on the table, one per 2 cm of its surface, joined where neighbours are equally high.
"""
import json
import math
import os
import urllib.error
import urllib.request

import numpy as np
from robosuite.utils import transform_utils as T

URL = os.environ.get("CUROBO_URL", "http://127.0.0.1:8030")
CELL = 0.02


def ask(path, **body):
    request = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        return json.loads(e.read().decode())


def _matrix(wxyz):
    return T.quat2mat(np.array(wxyz)[[1, 2, 3, 0]])


class ArmPlanner:
    def __init__(self, world):
        """Must run on the simulator thread. Finds how the simulator's grip point sits on cuRobo's hand link."""
        self.world = world
        sim = world.env.sim
        body = sim.model.body_name2id("robot0_base")
        self.base, self.turn = np.array(sim.data.body_xpos[body]), sim.data.body_xmat[body].reshape(3, 3).copy()
        p, r = self._hand(world.joints())
        point = self.turn.T @ (np.array(world.obs["robot0_eef_pos"]) - self.base)
        self.offset = r.T @ (point - p)
        self.twist = r.T @ self.turn.T @ T.quat2mat(world.hand_quat())

    def _hand(self, joints):
        pose = ask("/fk", joints=[list(map(float, joints))])["poses"][0]
        return np.array(pose[:3]), _matrix(pose[3:])

    def expect(self, joints):
        """Grip point and hand orientation (world frame) that cuRobo's model gives for some joints."""
        p, r = self._hand(joints)
        return self.turn @ (p + r @ self.offset) + self.base, self.turn @ r @ self.twist

    def boxes(self, ignore=()):
        world = self.world
        table = float(world.table_height())
        names = [n for n in world.names() + world.fixtures() if n not in ignore]
        p = world.cloud(names, 0.008)
        out = [[0.45 + self.base[0], self.base[1], table - 0.06, 1.0, 1.4, 0.1]]  # the table itself
        p = p[(p[:, 2] > table + 0.005) & (np.abs(p[:, 1] - self.base[1]) < 0.6) & (p[:, 0] - self.base[0] > 0.12)]
        if len(p):
            cells = np.floor(p[:, :2] / CELL).astype(int)
            low = cells.min(0)
            grid = np.zeros(cells.max(0) - low + 1)
            np.maximum.at(grid, tuple((cells - low).T), p[:, 2] - table)
            done = np.zeros(grid.shape, dtype=bool)
            for i in range(grid.shape[0]):
                for j in range(grid.shape[1]):
                    if done[i, j] or grid[i, j] <= 0:
                        continue
                    fits = lambda a: np.all((a > 0) & (np.abs(a - grid[i, j]) < 0.02))
                    w = h = 1
                    while j + w < grid.shape[1] and fits(grid[i, j + w]) and not done[i, j + w]:
                        w += 1
                    while i + h < grid.shape[0] and fits(grid[i + h, j:j + w]) and not done[i + h, j:j + w].any():
                        h += 1
                    done[i:i + h, j:j + w] = True
                    top = grid[i:i + h, j:j + w].max()
                    at = (np.array([i + h / 2, j + w / 2]) + low) * CELL
                    out.append([at[0], at[1], table + top / 2, h * CELL, w * CELL, top])
        out = sorted(out, key=lambda b: -b[3] * b[4] * b[5])[:390]
        # The base stands upright and faces +x in these scenes, so boxes only need to be shifted.
        return [[b[0] - self.base[0], b[1] - self.base[1], b[2] - self.base[2], b[3], b[4], b[5]] for b in out]

    def balls(self, name):
        """Balls around a held object, in the frame of the hand."""
        p, r = self._hand(self.world.joints())
        points = ((self.world.points(name) - self.base) @ self.turn - p) @ r
        chosen = [points[0]]
        while len(chosen) < 24:  # spread out: always the point furthest from those chosen
            gap = np.min([np.linalg.norm(points - c, axis=1) for c in chosen], axis=0)
            if gap.max() < 0.012:
                break
            chosen.append(points[gap.argmax()])
        gap = np.min([np.linalg.norm(points - c, axis=1) for c in chosen], axis=0).max()
        return [[*map(float, c), float(min(gap * 0.7 + 0.004, 0.025))] for c in chosen]

    def plan(self, position=None, quat=None, joints=None, ignore=(), held=None):
        """A path as joint positions for every control step, or None and the reason."""
        ignore = tuple(ignore) + ((held,) if held else ())
        body = dict(start=[float(v) for v in self.world.joints()], boxes=self.boxes(ignore))
        if held:
            body["held"] = self.balls(held)
        if joints is not None:
            body.update(goal=[float(v) for v in joints], pose=False)
        else:
            r = self.turn.T @ T.quat2mat(np.array(quat)) @ self.twist.T
            p = self.turn.T @ (np.array(position, dtype=float) - self.base) - r @ self.offset
            q = T.mat2quat(r)
            body.update(goal=[*map(float, p), *map(float, q[[3, 0, 1, 2]])])
        answer = ask("/plan", **body)
        if not answer.get("ok"):
            return None, answer.get("why", "no answer")
        # cuRobo plans at the arm's limits; slow it down to a calm pace, slower still with something in the hand.
        path, step = np.array(answer["path"]), 0.045 if held else 0.07
        length = np.concatenate([[0], np.cumsum(np.abs(np.diff(path, axis=0)).max(1))])
        count = max(2, int(math.ceil(length[-1] / step)) + 1)
        ramp = np.linspace(0, 1, count + 6)
        ramp = ramp * ramp * (3 - 2 * ramp) * 0.5 + ramp * 0.5  # softer start and stop
        return np.stack([np.interp(ramp * length[-1], length, path[:, k]) for k in range(7)], 1), "%d ms" % answer["ms"]
