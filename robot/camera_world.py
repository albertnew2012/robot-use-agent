"""LIBERO again, but everything the programs and the agent learn about objects comes from cameras.

The robot's own state (joints, hand pose, gripper) and the camera calibration are used as on a real robot. The
simulator's object poses are used only by `truth`, for scoring. Python 3.8.
"""
import math

import numpy as np
from robosuite.utils import transform_utils as T
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

import perception
from libero_world import LiberoWorld

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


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
    # Things stand upright far more often than a few degrees off: prefer that if it fits about as well.
    up = best[1] @ np.array([0.0, 0.0, 1.0])
    lean = math.atan2(np.hypot(up[0], up[1]), up[2])
    if 0 < lean < math.radians(14):
        axis = np.cross(up, [0.0, 0.0, 1.0])
        upright = _turn(axis / np.linalg.norm(axis), lean) @ best[1]
        if gap(upright) < best[0] + 0.0015:
            return upright, gap(upright)
    return best[1], best[0]


# Always looked for at a first look, so that names are plain and stay the same whatever words the agent chooses.
PLAIN = ("bottle", "can", "box", "carton", "bowl", "plate", "mug", "basket", "coffee pot", "book", "frying pan")


class CameraWorld:
    hz, pos_scale, rot_scale = LiberoWorld.hz, LiberoWorld.pos_scale, LiberoWorld.rot_scale
    low, high, empty_width = LiberoWorld.low, LiberoWorld.high, LiberoWorld.empty_width

    TRAVEL = 0.16  # how far a small drawer pulls out, in metres; cannot be seen beforehand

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
        self.scene, self.every, self.table = np.zeros((0, 3)), np.zeros((0, 3)), None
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
        if prompts and not self.prompts:
            prompts = PLAIN + tuple(prompts)
        self.new_words = any(p not in self.prompts for p in prompts)
        self.prompts += [p for p in prompts if p not in self.prompts]
        if not self.prompts:
            return
        # A quick look asks only for the names in use; if something is missing, look again with every word.
        words = self.prompts if self.new_words else sorted({t["label"] for t in self.things.values()})
        self._look(words)
        if words != self.prompts and any(t["lost"] for t in self.things.values()):
            self._look(self.prompts)

    def _look(self, words):
        views = self._capture()
        self.pictures = {k: v[0] for k, v in views.items()}
        self.seen_points = {k: v[1].astype(np.float32) for k, v in views.items()}
        found = perception.find(views, words, self.near, self.far, PLAIN)
        for f in found:
            f["colour"] = np.mean([self.pictures[c][m].mean(0) for c, m in f["seen"].items()], axis=0) / 255
        self._update(found)
        self._surroundings(views)
        self._still_there()

    def _still_there(self):
        """A thing without an outline is still there if the depth pictures show a surface where it should be."""
        tree = cKDTree(self.every) if len(self.every) else None
        for n, t in self.things.items():
            released = t.pop("released", False)
            if tree is None or not t["lost"] or (self.hold and self.hold[0] == n):
                continue
            share, drop = max((float(np.mean(tree.query(t["points"] - [0, 0, d])[0] < 0.008)), -d)
                              for d in np.arange(0, 0.12 if released else 0.001, 0.005))
            if share > 0.4 and np.ptp(t["points"][:, 2]) > 0.03:
                t["points"], t["lost"] = t["points"] + [0, 0, drop], False

    def _capture(self):
        return perception.capture(self.env.sim)

    def _robot_shape(self):
        """Where the robot's own parts are and how big: known from its joints."""
        sim = self.env.sim
        parts = [i for i in range(sim.model.ngeom)
                 if str(sim.model.body_id2name(sim.model.geom_bodyid[i])).startswith(("robot0", "gripper0", "mount0"))]
        return np.array(sim.data.geom_xpos[parts]), np.array(sim.model.geom_rbound[parts])

    def _update(self, found):
        old = list(self.things)
        gone = 9.0
        cost = np.full((len(old), len(found)), gone)
        for i, n in enumerate(old):
            t = self.things[n]
            size = np.sort(np.ptp(t["first"], axis=0))
            for j, f in enumerate(found):
                biggest = np.linalg.norm(np.ptp(t["first"], axis=0))
                if set(t["labels"]) & set(f["labels"]) and np.ptp(f["points"], axis=0).max() < 1.25 * biggest + 0.01:
                    cost[i, j] = (0.5 * np.linalg.norm(_middle(self.points(n)) - _middle(f["points"]))
                                  + 1.0 * np.linalg.norm(t["colour"] - f["colour"])
                                  + 2.0 * np.linalg.norm(size - np.sort(np.ptp(f["points"], axis=0))))
                    if "handle" in t["label"]:  # handles look alike, but a drawer never changes height
                        cost[i, j] += 20 * abs(_middle(t["first"])[2] - _middle(f["points"])[2])
        rows, columns = linear_sum_assignment(cost) if old and found else ((), ())
        used = set()
        for i, j in zip(rows, columns):
            if cost[i, j] < 1.2:
                t, f = self.things[old[i]], found[j]
                used.add(j)
                for k, v in f["labels"].items():
                    t["labels"][k] = max(v, t["labels"].get(k, 0))
                if t["furniture"]:  # does not move or fall: an open drawer only changes how it looks
                    t["seen"], t["lost"] = f["seen"], False
                    continue
                still = len(t["points"]) and np.linalg.norm(_middle(t["points"]) - _middle(f["points"])) < 0.006
                # Partly hidden: if what is seen fits the place and shape we expect, keep the full known shape. Expected is
                # where it was last seen, or where the hand has just let go of it.
                expected = self.points(old[i])
                fits, drop = 0, 0.0
                if len(expected):
                    tree = cKDTree(expected)
                    for d in np.arange(0, 0.12 if t.get("released") else 0.001, 0.005):  # it may have dropped a bit
                        now = np.mean(tree.query(f["points"] + [0, 0, d])[0] < 0.012)
                        if now > fits + 0.02:
                            fits, drop = now, d
                flat = np.ptp(t["points"][:, 2]) < 0.035 and perception.shared(expected, f["points"]) > 0.6
                covered = self.hold is None and (fits > 0.85 or flat and np.linalg.norm(
                    self.foot(old[i]) - _middle(f["points"][f["points"][:, 2] < f["points"][:, 2].min() + 0.02])[:2]) < 0.03)
                t["seen"], t["lost"] = f["seen"], False
                if covered:
                    t["points"] = expected - [0, 0, drop]
                    continue
                if not (still and self.hold is None):
                    t["rot"], t["gap"] = fit(t["first"], f["points"])
                t["points"] = f["points"]
                if self.hold and self.hold[0] == old[i]:
                    self.hold = (old[i],) + self._hand()  # seen in the hand: follow it from here
        for i, n in enumerate(old):
            if n not in [old[a] for a, b in zip(rows, columns) if cost[a, b] < 1.2]:
                self.things[n]["lost"] = not self.things[n]["furniture"]  # hidden or gone: keep the last known place
        for j, f in enumerate(found):
            if j in used or any(perception.shared(f["points"], self.points(n)) > 0.3 for n in old
                                if not self.things[n]["lost"]):
                continue  # known already, or a mix-up of known things standing close together
            if self.things and len(f["seen"]) < 2 and not self.new_words:
                continue  # one camera alone may be wrong; at a first look it is worth a name
            label = max(f["labels"], key=lambda k: f["labels"][k] + (0.1 if k in PLAIN else 0))
            stem = label.replace(" ", "_")
            n = "%s_%d" % (stem, 1 + sum(k.rsplit("_", 1)[0] == stem for k in self.things))
            size = np.ptp(f["points"], axis=0)
            fixed = np.prod(size) > 0.0055 or size[2] < 0.008 and size[:2].max() > 0.08  # big, or flat like a burner
            self.things[n] = dict(label=label, labels=dict(f["labels"]), furniture=bool(fixed),
                                  colour=f["colour"], points=f["points"], first=f["points"], seen=f["seen"],
                                  first_at=_middle(f["points"]), rot=np.eye(3), gap=0.0, lost=False)

    def _surroundings(self, views):
        """Everything else that could be hit: seen surface that is neither a known thing nor the robot."""
        spots, reach = self._robot_shape()
        links = cKDTree(spots)

        def not_robot(p):
            d, i = links.query(p)
            return p[d > np.minimum(reach[i], 0.12) + 0.02]

        keep, every = [], []
        for camera, (_, points) in views.items():
            known = np.zeros(points.shape[:2], dtype=bool)
            for t in self.things.values():
                if camera in t["seen"] and not t["lost"]:
                    known |= t["seen"][camera]
            inside = np.all((points > self.near) & (points < self.far), axis=2)
            every.append(not_robot(perception.thin(points[inside][::2], 0.006)))
            keep.append(not_robot(perception.thin(points[inside & ~perception.grow(known)][::3], 0.008)))
        self.every = perception.thin(np.concatenate(every), 0.006)
        p = perception.thin(np.concatenate(keep), 0.008)
        if self.table is None:
            level, count = np.unique(np.round(p[:, 2] / 0.004).astype(int), return_counts=True)
            self.table = float(level[count.argmax()] * 0.004)
        # Nothing on these tables is taller than 25 cm; higher up are only remains of the arm.
        self.scene = p[(p[:, 2] > self.table + 0.012) & (p[:, 2] < self.table + 0.25)]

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

    def foot(self, name):
        """Middle of what it stands on: a handle does not count."""
        p = self.points(name)
        return _middle(p[p[:, 2] < p[:, 2].min() + 0.02])[:2]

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
            self.things[name].update(points=points, rot=rot, released=True)
            self.hold = None

    def marked(self, camera="agentview", size=768):
        """The picture with an outline and a name on everything found."""
        im = self.pictures[camera].copy()
        colours = [(255, 60, 60), (60, 220, 60), (70, 160, 255), (255, 210, 0), (255, 90, 255), (0, 230, 230), (255, 140, 0)]
        labels = []
        for i, n in enumerate(self.names()):
            t = self.things[n]
            if t["lost"] or camera not in t["seen"]:
                continue
            mask, colour = t["seen"][camera], colours[i % len(colours)]
            im[perception.grow(mask, 3) & ~mask] = colour
            y, x = np.where(mask)
            labels.append((n, int(x.min()), int(y.min()), colour))
        im = Image.fromarray(im)
        d = ImageDraw.Draw(im)
        font = ImageFont.truetype(FONT, 20)
        for n, x, y, colour in labels:
            box = d.textbbox((x, max(0, y - 26)), n, font=font)
            d.rectangle([box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2], fill=(0, 0, 0))
            d.text((x, max(0, y - 26)), n, font=font, fill=colour)
        return np.asarray(im.resize((size, size), Image.LANCZOS))

    def close_ups(self, size=230, most=9):
        """Every thing cut out of the pictures that show it largest, side by side with its name: to read labels."""
        shown = [n for n, t in self.things.items() if not t["furniture"] and not t["lost"] and t["seen"]
                 and "handle" not in t["label"]][:most]
        if not shown or not self.pictures:
            return None
        sheet = Image.new("RGB", (size * len(shown), 3 * size + 24))
        d, font = ImageDraw.Draw(sheet), ImageFont.truetype(FONT, 16)
        for i, n in enumerate(shown):
            d.text((size * i + 6, 3), n, font=font, fill=(255, 255, 255))
            best = sorted(self.things[n]["seen"].items(), key=lambda s: -s[1].sum())[:3]
            for k, (camera, mask) in enumerate(best):
                rows, columns = np.where(mask)
                box = (columns.min() - 8, rows.min() - 8, columns.max() + 8, rows.max() + 8)
                cut = Image.fromarray(self.pictures[camera]).crop([int(v) for v in box])
                scale = (size - 6) / max(cut.size)
                cut = cut.resize([max(1, int(v * scale)) for v in cut.size], Image.LANCZOS)
                sheet.paste(cut, (size * i + 3, 24 + size * k + 3))
        return np.asarray(sheet)

    def mark_place(self, name, x, y, camera="birdview"):
        """Name the flat place at a point of the picture from above (0 to 1000 from left and from top)."""
        if not self.pictures:
            return {"error": "look first"}
        size = perception.SIZE
        u, v = (min(size - 1, max(0, int(c / 1000.0 * size))) for c in (x, y))
        at = self.seen_points[camera][v, u].astype(float)
        if np.any(at < self.near) or np.any(at > self.far):
            return {"error": "that point is outside the robot's reach"}
        every = np.concatenate([perception.thin(p.reshape(-1, 3)[::5].astype(float), 0.006) for p in self.seen_points.values()])
        cell = lambda p: {tuple(c) for c in np.round((p[:, :2] - at[:2]) / 0.008).astype(int)}
        for reach in (0.035, 0.055):
            # The floor there, even if the point hit a wall or a rim.
            column = every[np.linalg.norm(every[:, :2] - at[:2], axis=1) < reach]
            if len(column) > 5:
                at[2] = np.percentile(column[:, 2], 10)
            flat = every[(np.abs(every[:, 2] - at[2]) < 0.008) & (np.linalg.norm(every[:, :2] - at[:2], axis=1) < 0.12)]
            walls = every[(every[:, 2] > at[2] + 0.02) & (every[:, 2] < at[2] + 0.2)]
            cells = cell(flat) - cell(walls)  # a thin wall separates two patches of the same height
            near = lambda c: sum((c[0] + a, c[1] + b) in cells for a in (-1, 0, 1) for b in (-1, 0, 1))
            solid = [c for c in cells if near(c) >= 7]
            if solid:
                break
        else:
            return {"error": "no flat place there"}
        todo, area = [min(solid, key=lambda c: c[0] ** 2 + c[1] ** 2)], set()
        while todo:  # the connected flat patch around the point
            c = todo.pop()
            if c in area:
                continue
            area.add(c)
            todo += [n for n in ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)) if n in cells]
        area = np.array(sorted(area)) * 0.008 + at[:2]
        low, high = area.min(0), area.max(0)
        half = np.maximum((high - low) / 2, 0.01)
        key = name.strip().replace(" ", "_")
        self.places[key] = (np.append((low + high) / 2, at[2] + 0.05), np.append(half, 0.05))
        return dict(place=key, position=at.round(3).tolist(), centre=((low + high) / 2).round(3).tolist(),
                    size_cm=(200 * half).round(1).tolist())

    def regions(self):
        """Inside of open containers, and places the agent has marked: centre and half size."""
        out = dict(self.places)
        for n in self.names():
            p = self.points(n)
            low, high = p.min(0), p.max(0)
            middle, half = (low + high) / 2, (high - low) / 2
            if not 0.035 < high[2] - low[2] < 0.18 or self.lean(n)[1] > 0.4 or "handle" in self.things[n]["label"]:
                continue
            inner = self.every[np.all(np.abs(self.every[:, :2] - middle[:2]) < 0.45 * half[:2], axis=1)]
            inner = inner[(inner[:, 2] > low[2] - 0.01) & (inner[:, 2] < high[2] + 0.02)]
            for m in self.names():  # what already lies in it is not its floor
                if m != n and len(inner):
                    inner = inner[cKDTree(self.points(m)).query(inner)[0] > 0.012]
            if len(inner) > 10 and high[2] - np.percentile(inner[:, 2], 60) > 0.03:
                floor = np.percentile(inner[:, 2], 10)
                size = np.array([0.75 * half[0], 0.75 * half[1], (high[2] - floor) / 2])
                out[n + "_contain_region"] = (np.array([middle[0], middle[1], (high[2] + floor) / 2]), size)
        for n, d in self.drawers().items():  # inside of a drawer that is open
            deep = d["open"] * d["travel"]
            if deep < 0.08:
                continue
            across, p = np.array([-d["way"][1], d["way"][0], 0.0]), self.every - d["handle"]
            back, side = -(p @ d["way"]), p @ across
            front = (back > 0.02) & (back < 0.06) & (np.abs(p[:, 2]) < 0.03) & (np.abs(side) < 0.2)
            inner = (back > 0.06) & (back < deep) & (np.abs(side) < 0.05) & (p[:, 2] < 0.05) & (p[:, 2] > -0.08)
            if front.sum() < 10 or inner.sum() < 10:
                continue
            left, right = np.percentile(side[front], [2, 98])
            floor, top = np.percentile(p[inner, 2], 10), np.percentile(p[front, 2], 98)
            if top - floor < 0.015:
                continue
            middle = d["handle"] - d["way"] * (0.05 + deep) / 2 + across * (left + right) / 2 + [0, 0, (floor + top) / 2]
            size = np.abs(d["way"]) * (deep - 0.05) / 2 + np.abs(across) * 0.4 * (right - left) + [0, 0, (top - floor) / 2]
            out[n + "_inside"] = (middle, size)
        return out

    def drawers(self):
        """Drawers, from their handles: a drawer opens square to its handle, away from the furniture behind it."""
        seen = []
        for n in self.names():
            if "handle" not in self.things[n]["label"]:
                continue
            p, at = self.points(n), self.position(n)
            flat = p[:, :2] - p[:, :2].mean(0)
            _, axes = np.linalg.eigh(flat.T @ flat)
            way = np.append(axes[:, 0], 0.0)
            around = self.every[(self.every[:, 2] > self.table + 0.02) & (np.abs(self.every[:, 2] - at[2]) < 0.05)]
            behind = around[np.linalg.norm(around[:, :2] - at[:2], axis=1) < 0.2]
            vote = (behind.mean(0) - at) @ way if len(behind) else 0.0  # where the furniture is, seen along `way`
            seen.append((n, at, way, vote))
        columns = []  # handles above each other, in line and facing the same way: one cabinet
        for n, at, way, vote in sorted(seen, key=lambda h: -h[1][2]):
            across = np.array([-way[1], way[0], 0.0])
            for c in columns:
                same = way @ c[0][2]
                if abs(same) > 0.9 and abs((at - c[0][1]) @ across) < 0.05 and np.linalg.norm(at - c[0][1]) < 0.4:
                    c.append((n, at, way * np.sign(same), vote * np.sign(same)))
                    break
            else:
                columns.append([(n, at, way, vote)])
        # The whole stack faces one way: a single handle, such as that of an open drawer, can be misjudged.
        columns = [[(n, at, way if sum(h[3] for h in c) <= 0 else -way) for n, at, way, _ in c] for c in columns]
        if any(len(c) > 1 for c in columns):  # beside a stack of drawers a lone handle is most likely something else
            columns = [c for c in columns if len(c) > 1]
        out = {}
        for i, c in enumerate(columns):
            words = {1: ["only"], 2: ["top", "bottom"], 3: ["top", "middle", "bottom"]}.get(
                len(c), ["level_%d_from_top" % (k + 1) for k in range(len(c))])
            way = c[0][2]
            # Shut is where the innermost handle of the cabinet is, now or at the first look.
            shut = min(min(at @ way, self.first_position(n) @ way) for n, at, _ in c)
            for (n, at, _), word in zip(c, words):
                p = self.points(n)
                reach = p @ way
                name = "drawer_" + word + ("_%d" % (i + 1) if len(columns) > 1 else "")
                out[name] = dict(way=way, open=float(np.clip((at @ way - shut) / self.TRAVEL, 0, 1)), travel=self.TRAVEL,
                                 handle=_middle(p[reach > reach.max() - 0.012]), thing=n)
        return out

    def locate(self, name):
        names, regions = self.names(), self.regions()
        key = name.strip().replace(" ", "_")
        everything = names + sorted(regions)
        if key not in names and key not in regions:  # a nickname, if it fits one thing clearly best
            word = name.strip().replace("_", " ").lower()
            fits = sorted(((t["labels"].get(word, 0), n) for n, t in self.things.items()), reverse=True)
            if fits and fits[0][0] > 0.4 and (len(fits) == 1 or fits[1][0] < fits[0][0] - 0.25):
                key = fits[0][1]
        if key in regions:
            return [round(float(v), 3) for v in regions[key][0]], everything
        if key not in names:
            return None, everything
        return [round(float(v), 3) for v in self.position(key)], everything

    def describe(self):
        self.look()
        return self.recall()

    def recall(self):
        """What stands where, as last seen."""
        out, regions = {}, self.regions()
        for n in self.names():
            p, at = self.points(n), np.append(self.foot(n), self.position(n)[2])
            spots = []
            for m in self.names():
                q = self.points(m)
                if m == n:
                    continue
                under = q[np.hypot(q[:, 0] - at[0], q[:, 1] - at[1]) < 0.03]
                flat = np.ptp(q[:, 2]) < 0.035  # a burner or plate: its middle is hidden by what stands on it
                over = np.all(np.abs(at[:2] - _middle(q)[:2]) < 0.5 * np.ptp(q[:, :2], axis=0))
                if (len(under) > 5 and abs(np.percentile(under[:, 2], 90) - p[:, 2].min()) < 0.015) or \
                        (flat and over and abs(np.median(q[:, 2]) - p[:, 2].min()) < 0.02 and np.ptp(p[:, 2]) > 0.03):
                    spots.append(m)
            for m, (centre, half) in regions.items():
                if not m.startswith(n) and np.all(np.abs(at[:2] - centre[:2]) < half[:2]) and \
                        -0.03 < p[:, 2].min() - (centre[2] - half[2]) < 2 * half[2] + 0.04:
                    spots.append(m)
            out[n] = dict(position=self.position(n).round(3).tolist(), leans_degrees=int(round(math.degrees(self.lean(n)[1]))),
                          on_or_in=spots or ["table or other surface"])
            if self.things[n]["lost"]:
                out[n]["on_or_in"] = ["unknown: not seen now"]
                out[n]["note"] = "last seen at this position, on or in: " + ", ".join(spots or ["table or other surface"])
            if self.hold and self.hold[0] == n:
                out[n]["on_or_in"] = ["held by the gripper"]
        drawers = {n: "%d%% open" % round(100 * d["open"]) for n, d in self.drawers().items()}
        changes = []
        for n in self.names():
            t, moved = self.things[n], 100 * np.linalg.norm(self.position(n) - self.first_position(n))
            if t["lost"]:
                changes.append("%s is not seen any more" % n)
            elif "handle" not in t["label"] and (moved > 3 or out[n]["leans_degrees"] > 12):
                changes.append("%s has moved %d cm%s" % (n, round(moved), ", LEANS %d degrees" % out[n]["leans_degrees"]
                                                       if out[n]["leans_degrees"] > 12 else " and stands upright"))
        changes += ["%s is open" % n for n, d in self.drawers().items() if d["open"] > 0.15]
        return dict(changes_since_first_look=changes or ["nothing"], objects=out, drawers=drawers, places=sorted(regions))
