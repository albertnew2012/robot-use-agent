"""LIBERO again, but everything the programs and the agent learn about objects comes from cameras.

The robot's own state (joints, hand pose, gripper) and the camera calibration are used as on a real robot. The
simulator's object poses are used only by `truth`, for scoring. Python 3.8.
"""
import math

import numpy as np
from robosuite.utils import transform_utils as T
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

import perception
from libero_world import LiberoWorld


def _turn(axis, angle):
    q = np.append(np.asarray(axis, dtype=float) * math.sin(angle / 2), math.cos(angle / 2))
    return T.quat2mat(q)


def _middle(p):
    return (p.min(0) + p.max(0)) / 2


def fit(old, new):
    """Rotation that turns the old point cloud into the new one, and the remaining gap. Small turns are preferred."""
    a, b = old - _middle(old), new - _middle(new)
    a, b = a[:: max(1, len(a) // 350)], b[:: max(1, len(b) // 350)]
    tree = cKDTree(b)

    def gap(r, shift=0.0):
        moved = a @ r.T
        moved = moved - _middle(moved) + shift
        there, back = tree.query(moved)[0], cKDTree(moved).query(b)[0]
        return (np.sort(there)[: int(0.85 * len(there))].mean() + np.sort(back)[: int(0.85 * len(back))].mean()) / 2

    tries = []
    for lean in np.radians([0, 15, 30, 50, 70, 90]):
        for way in ([0.0] if lean == 0 else np.arange(0, 2 * math.pi, math.pi / 6)):
            for yaw in np.radians(np.arange(-180, 180, 30)):
                r = _turn([-math.sin(way), math.cos(way), 0], lean) @ _turn([0, 0, 1], yaw)
                tries.append((r, 0.0004 * abs(yaw) + 0.0008 * lean))
    coarse = sorted(((gap(r) + c, i) for i, (r, c) in enumerate(tries)))[:6]
    best = (9.0, np.eye(3))
    for _, i in coarse:
        r, cost = tries[i]
        for _ in range(12):  # a few rounds of closest-point fitting
            moved = a @ r.T
            moved = moved - _middle(moved)
            near = b[tree.query(moved)[1]]
            u, _, vt = np.linalg.svd((moved - moved.mean(0)).T @ (near - near.mean(0)))
            d = np.sign(np.linalg.det(vt.T @ u.T))
            r = vt.T @ np.diag([1, 1, d]) @ u.T @ r
        best = min(best, (gap(r) + cost, r), key=lambda t: t[0])
    return best[1], best[0]


class CameraWorld:
    hz, pos_scale, rot_scale = LiberoWorld.hz, LiberoWorld.pos_scale, LiberoWorld.rot_scale
    low, high, empty_width = LiberoWorld.low, LiberoWorld.high, LiberoWorld.empty_width

    # Pure geometry: the same code as with the simulator's own shapes.
    lying_direction, level_quat = LiberoWorld.lying_direction, LiberoWorld.level_quat
    upright_quat, hand_direction = LiberoWorld.upright_quat, LiberoWorld.hand_direction
    tilt, grasp_plans, turned = LiberoWorld.tilt, LiberoWorld.grasp_plans, LiberoWorld.turned
    long_axis, cloud, facing = LiberoWorld.long_axis, LiberoWorld.cloud, LiberoWorld.facing

    def __init__(self, *args, **kwargs):
        self.truth = LiberoWorld(*args, **kwargs)
        self.task, self.env = self.truth.task, self.truth.env
        self.start_position, self.start_quat = self.truth.start_position, self.truth.start_quat
        self.start_joints = self.truth.start_joints
        self.things, self.prompts, self.places, self.hold, self.pictures = {}, [], {}, None, {}
        self.scene, self.table = np.zeros((0, 3)), None
        x, y, z = self.start_position
        self.near, self.far = np.array([-0.5, -0.45, z - 0.35]), np.array([0.4, 0.45, z + 0.1])  # the robot's reach
        perception.aim_cameras(self.env.sim, np.array([-0.08, 0.0, z - 0.25]))

    # ---- the robot itself, and scoring ----
    def __getattr__(self, name):
        if name in ("step", "joints", "joint_margin", "step_joints", "observe", "render", "hand_quat", "base",
                    "turn_to", "success", "at_rest", "make_policy", "disturb", "obs"):
            return getattr(self.truth, name)
        raise AttributeError(name)

    def _hand(self):
        return np.array(self.obs["robot0_eef_pos"]), T.quat2mat(self.hand_quat())

    # ---- looking ----
    def look(self, prompts=()):
        """Take pictures and find things again, plus anything newly asked for."""
        self.prompts += [p for p in prompts if p not in self.prompts]
        if not self.prompts:
            return
        views = perception.capture(self.env.sim)
        self.pictures = {k: v[0] for k, v in views.items()}
        found = perception.find(views, self.prompts, self.near, self.far)
        for f in found:
            f["colour"] = np.mean([self.pictures[c][m].mean(0) for c, m in f["seen"].items()], axis=0) / 255
        self._update(found)
        self._surroundings(views)

    def _update(self, found):
        old = list(self.things)
        gone = 9.0
        cost = np.full((len(old), len(found)), gone)
        for i, n in enumerate(old):
            t = self.things[n]
            size = np.sort(np.ptp(t["first"], axis=0))
            for j, f in enumerate(found):
                if t["label"] in f["labels"]:
                    cost[i, j] = (0.5 * np.linalg.norm(_middle(self.points(n)) - _middle(f["points"]))
                                  + 1.0 * np.linalg.norm(t["colour"] - f["colour"])
                                  + 2.0 * np.linalg.norm(size - np.sort(np.ptp(f["points"], axis=0))))
        rows, columns = linear_sum_assignment(cost) if old and found else ((), ())
        used = set()
        for i, j in zip(rows, columns):
            if cost[i, j] < 1.2:
                t, f = self.things[old[i]], found[j]
                used.add(j)
                still = len(t["points"]) and np.linalg.norm(_middle(t["points"]) - _middle(f["points"])) < 0.006
                if not (still and self.hold is None):
                    t["rot"], t["gap"] = fit(t["first"], f["points"])
                t["points"], t["seen"], t["lost"] = f["points"], f["seen"], False
                if self.hold and self.hold[0] == old[i]:
                    self.attach(old[i])
        for i, n in enumerate(old):
            if n not in [old[a] for a, b in zip(rows, columns) if cost[a, b] < 1.2]:
                self.things[n]["lost"] = True  # hidden or gone: keep the last known place
        for j, f in enumerate(found):
            if j in used:
                continue
            label = max(f["labels"], key=f["labels"].get)
            stem = label.replace(" ", "_")
            n = "%s_%d" % (stem, 1 + sum(k.rsplit("_", 1)[0] == stem for k in self.things))
            self.things[n] = dict(label=label, colour=f["colour"], points=f["points"], first=f["points"], seen=f["seen"],
                                  first_at=_middle(f["points"]), rot=np.eye(3), gap=0.0, lost=False)

    def _surroundings(self, views):
        """Everything else that could be hit: seen surface that is neither a known thing nor the robot."""
        sim = self.env.sim
        robot = [i for i in range(sim.model.ngeom)
                 if str(sim.model.body_id2name(sim.model.geom_bodyid[i])).startswith(("robot0", "gripper0", "mount0"))]
        links = cKDTree(sim.data.geom_xpos[robot])
        reach = sim.model.geom_rbound[robot]
        keep = []
        for camera, (_, points) in views.items():
            known = np.zeros(points.shape[:2], dtype=bool)
            for t in self.things.values():
                if camera in t["seen"] and not t["lost"]:
                    known |= t["seen"][camera]
            p = points[~perception.grow(known)]
            p = p[np.all((p > self.near) & (p < self.far), axis=1)]
            p = perception.thin(p[::3], 0.008)
            d, i = links.query(p)
            keep.append(p[d > np.minimum(reach[i], 0.12) + 0.02])
        p = perception.thin(np.concatenate(keep), 0.008)
        if self.table is None:
            level, count = np.unique(np.round(p[:, 2] / 0.004).astype(int), return_counts=True)
            self.table = float(level[count.argmax()] * 0.004)
        self.scene = p[p[:, 2] > self.table + 0.012]

    # ---- what the programs ask ----
    def names(self):
        return sorted(self.things)

    def fixtures(self):
        return ["surroundings"]

    def points(self, name):
        if name == "surroundings":
            return self.scene
        t = self.things[name]
        if self.hold and self.hold[0] == name:
            _, at, rot = self.hold
            hand, turn = self._hand()
            return (t["points"] - at) @ (turn @ rot.T).T + hand
        return t["points"]

    def _rot(self, name):
        rot = self.things[name]["rot"]
        if self.hold and self.hold[0] == name:
            rot = self._hand()[1] @ self.hold[2].T @ rot
        return rot

    def position(self, name):
        return _middle(self.points(name))

    def first_position(self, name):
        return self.things[name]["first_at"]

    def lean(self, name):
        up = self._rot(name) @ np.array([0.0, 0.0, 1.0])
        axis = np.cross([0.0, 0.0, 1.0], up)
        size = np.linalg.norm(axis)
        return (axis / size if size > 1e-6 else np.array([1.0, 0.0, 0.0])), math.atan2(size, float(up[2]))

    def turn_from_start(self, name):
        r = self._rot(name).T
        return math.atan2(r[1, 0] - r[0, 1], r[0, 0] + r[1, 1])

    def table_height(self):
        return self.table

    def attach(self, name):
        """The gripper has closed on it: from now on it moves with the hand."""
        points, rot = self.points(name), self._rot(name)
        self.things[name].update(points=points, rot=rot)
        self.hold = (name,) + self._hand()

    def detach(self):
        if self.hold:
            name = self.hold[0]
            points, rot = self.points(name), self._rot(name)
            self.things[name].update(points=points, rot=rot)
            self.hold = None

    def regions(self):
        """Inside of open containers, and places the agent has marked: centre and half size."""
        out = dict(self.places)
        for n in self.names():
            p = self.points(n)
            low, high = p.min(0), p.max(0)
            middle, half = (low + high) / 2, (high - low) / 2
            inner = p[np.all(np.abs(p[:, :2] - middle[:2]) < 0.45 * half[:2], axis=1)]
            if len(inner) > 10 and high[2] - np.percentile(inner[:, 2], 60) > 0.03 and self.lean(n)[1] < 0.4:
                floor = np.percentile(inner[:, 2], 10)
                size = np.array([0.75 * half[0], 0.75 * half[1], (high[2] - floor) / 2])
                out[n + "_contain_region"] = (np.array([middle[0], middle[1], (high[2] + floor) / 2]), size)
        return out

    def drawers(self):
        return {}

    def locate(self, name):
        names, regions = self.names(), self.regions()
        key = name.strip().replace(" ", "_")
        everything = names + sorted(regions)
        if key in regions:
            return [round(float(v), 3) for v in regions[key][0]], everything
        if key not in names:
            return None, everything
        return [round(float(v), 3) for v in self.position(key)], everything

    def describe(self):
        self.look()
        out, regions = {}, self.regions()
        for n in self.names():
            p, at = self.points(n), self.position(n)
            spots = []
            for m in self.names():
                q = self.points(m)
                under = q[np.hypot(q[:, 0] - at[0], q[:, 1] - at[1]) < 0.03]
                if m != n and len(under) > 5 and abs(np.percentile(under[:, 2], 90) - p[:, 2].min()) < 0.015:
                    spots.append(m)
            for m, (centre, half) in regions.items():
                if not m.startswith(n) and np.all(np.abs(at[:2] - centre[:2]) < half[:2]) and \
                        -0.03 < p[:, 2].min() - (centre[2] - half[2]) < 2 * half[2] + 0.04:
                    spots.append(m)
            out[n] = dict(position=at.round(3).tolist(), leans_degrees=int(round(math.degrees(self.lean(n)[1]))),
                          on_or_in=spots or ["table or other surface"])
            if self.things[n]["lost"]:
                out[n]["note"] = "not seen now; this is where it was last seen"
            if self.hold and self.hold[0] == n:
                out[n]["on_or_in"] = ["held by the gripper"]
        return dict(objects=out, places=sorted(regions))
