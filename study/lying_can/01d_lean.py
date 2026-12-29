"""01d - Standing or lying: turn the can's cloud from the first look until it fits the cloud from the second look.

A cloud of points has no "up" of its own. What is known is how the thing looked when it was first seen (look A, the
start of the episode), and it is taken to stand upright then. For a later look (B) the question is: by what rotation
does the first cloud have to be turned to lie on the new one? The angle between the turned "up" and the room's "up"
is how far the thing leans: near 0 it stands, near 90 it lies on its side.

Three parts:
  1. Which thing of look B is which thing of look A? By place, colour and size (it may have moved, so place counts least).
  2. The rotation: try 732 orientations coarsely, keep the six that fit best, refine each by closest-point fitting.
  3. The lean from that rotation. The programs take more than 50 degrees as "fallen over" (cap_programs._raise_if_fallen).

In the repo this is camera_world.CameraWorld._update (part 1), camera_world.fit (part 2) and CameraWorld.lean (part 3).
Only at the very end the simulator's own answer is read from truth.json, to compare.

    ./study/lying_can/run.sh 01d        (reads things_*.npz, truth.json; writes 01d_fit.jpg)
"""
import itertools
import json
import math
import os

for _threads in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_threads, "1")  # thousands of tiny matrix products: many threads only get in each other's way

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "lying_can")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FALLEN = 50  # degrees


def middle(points):
    return (points.min(0) + points.max(0)) / 2


def load(name):
    d = np.load(os.path.join(DATA, "things_%s.npz" % name))
    return [dict(points=d["thing%d_points" % i], colour=d["thing%d_colour" % i]) for i in range(len(d.files) // 2)]


# ---- part 1: which is which ----
def difference(old, new):
    """How unlike two clouds are: place counts a little, colour more, size most (as in CameraWorld._update)."""
    place = np.linalg.norm(middle(old["points"]) - middle(new["points"]))
    colour = np.linalg.norm(old["colour"] - new["colour"])
    size = np.linalg.norm(np.sort(np.ptp(old["points"], axis=0)) - np.sort(np.ptp(new["points"], axis=0)))
    return 0.5 * place + 1.0 * colour + 2.0 * size


def pair_up(first, now):
    """For each thing of the first look, the thing of the later look it most likely is: the pairing with the least total
    difference. (The repo uses scipy's linear_sum_assignment; with two cans, trying every pairing is as good.)"""
    cost = np.array([[difference(a, b) for b in now] for a in first])
    best = min(itertools.permutations(range(len(now)), min(len(first), len(now))),
               key=lambda order: sum(cost[i, j] for i, j in enumerate(order)))
    return cost, {i: j for i, j in enumerate(best) if cost[i, j] < 1.2}


# ---- part 2: the rotation ----
def turn(axis, angle):
    """Rotation matrix for a turn by `angle` about `axis` (Rodrigues' formula)."""
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def nearest(a, b):
    """For every point of a: the distance to its nearest point of b, and which one that is."""
    squared = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T  # all distances at once
    which = squared.argmin(1)
    return np.sqrt(np.maximum(squared[np.arange(len(a)), which], 0)), which


def fit(old, new, tell=None):
    """Rotation that turns the old cloud into the new one, and the gap that remains (metres). Small turns are preferred."""
    a, b = old - middle(old), new - middle(new)  # only the shape matters here, not the place
    a, b = a[:: max(1, len(a) // 350)], b[:: max(1, len(b) // 350)]  # about 350 points each are enough

    def gap(r):
        """Mean distance between the turned old cloud and the new one, both ways, without the worst 15 percent."""
        moved = a @ r.T
        moved = moved - middle(moved)
        there, back = nearest(moved, b)[0], nearest(b, moved)[0]
        return (np.sort(there)[: int(0.85 * len(there))].mean() + np.sort(back)[: int(0.85 * len(back))].mean()) / 2

    # Coarse: lean by 0 to 90 degrees, toward every 30 degrees of the compass, turned about its own axis in steps of 30.
    tries = []
    for lean in np.radians([0, 15, 30, 50, 70, 90]):
        for toward in ([0.0] if lean == 0 else np.arange(0, 2 * math.pi, math.pi / 6)):
            for yaw in np.radians(np.arange(-180, 180, 30)):
                r = turn([-math.sin(toward), math.cos(toward), 0], lean) @ turn([0, 0, 1], yaw)
                tries.append((r, 0.0004 * abs(yaw) + 0.0008 * lean, lean, toward))  # a small penalty for turning far
    coarse = sorted(((gap(r) + penalty, i) for i, (r, penalty, _, _) in enumerate(tries)))[:6]
    if tell:
        tell("      %d orientations tried; the best fit with no turn at all leaves a gap of %.1f mm" % (len(tries), 1000 * gap(np.eye(3))))
        for value, i in coarse[:3]:
            tell("      coarse: lean %2.0f degrees toward %3.0f: gap %.1f mm" % (
                math.degrees(tries[i][2]), math.degrees(tries[i][3]), 1000 * (value - tries[i][1])))
    # Fine: closest-point fitting. Pair every point with its nearest point of the other cloud, find the rotation that
    # brings the pairs together best (an SVD), and repeat, since the pairs change as the cloud turns.
    best = (9.0, np.eye(3))
    for _, i in coarse:
        r, penalty = tries[i][:2]
        for _ in range(12):
            moved = a @ r.T
            moved = moved - middle(moved)
            partner = b[nearest(moved, b)[1]]
            u, _, vt = np.linalg.svd((moved - moved.mean(0)).T @ (partner - partner.mean(0)))
            d = np.sign(np.linalg.det(vt.T @ u.T))  # keeps it a rotation, not a mirror image
            r = vt.T @ np.diag([1, 1, d]) @ u.T @ r
        best = min(best, (gap(r) + penalty, r), key=lambda t: t[0])
    # Things stand upright far more often than a few degrees off: prefer that if it fits about as well.
    up = best[1] @ np.array([0.0, 0.0, 1.0])
    lean = math.atan2(np.hypot(up[0], up[1]), up[2])
    if 0 < lean < math.radians(14):
        axis = np.cross(up, [0.0, 0.0, 1.0])
        upright = turn(axis, lean) @ best[1]
        if gap(upright) < best[0] + 0.0015:
            return upright, gap(upright)
    return best[1], gap(best[1])


# ---- part 3: the lean ----
def lean_degrees(rotation):
    """Angle between where the thing's own "up" now points and straight up."""
    up = rotation @ np.array([0.0, 0.0, 1.0])
    return math.degrees(math.atan2(np.hypot(up[0], up[1]), up[2]))


def draw(rows):
    """Per can, seen from the side: the first cloud, the later cloud, and the first one turned onto the later one."""
    scale, w, h, pad, font = 1600, 330, 250, 40, ImageFont.truetype(FONT, 17)
    im = Image.new("RGB", (3 * w + 4 * pad, len(rows) * (h + 2 * pad) + pad), (24, 26, 32))
    pen = ImageDraw.Draw(im)
    for k, (name, first, now, rotation, text) in enumerate(rows):
        a, b = first - middle(first), now - middle(now)
        # Look from the side, across the direction in which the later cloud is longest on the table.
        way = np.linalg.svd(b[:, :2] - b[:, :2].mean(0))[2][0]
        turned = a @ rotation.T
        turned = turned - middle(turned)
        top = pad + k * (h + 2 * pad)
        pen.text((pad, top - 4), "%s: %s" % (name, text), fill=(255, 255, 255), font=font)
        panels = [("first look (A)", [(a, (110, 190, 255))]), ("later look (B)", [(b, (255, 170, 60))]),
                  ("A turned by the fitted rotation, on B", [(b, (255, 170, 60)), (turned, (255, 255, 255))])]
        for n, (label, clouds) in enumerate(panels):
            left = pad + n * (w + pad)
            pen.rectangle([left, top + 26, left + w, top + 26 + h], outline=(90, 90, 100))
            pen.text((left + 6, top + 30), label, fill=(170, 170, 180), font=font)
            for cloud, colour in clouds:
                for p in cloud:
                    x, y = left + w / 2 + (p[:2] @ way) * scale, top + 26 + h / 2 + 14 - p[2] * scale
                    if left < x < left + w and top + 26 < y < top + 26 + h:
                        pen.point((x, y), fill=colour)
    return im


def main():
    first, now = load("a"), load("b")
    print("look A has %d cans, look B has %d" % (len(first), len(now)))

    print("\n1. which is which (difference: 0 = alike; pairs above 1.2 are not accepted)")
    cost, pairs = pair_up(first, now)
    for i in range(len(first)):
        print("   can_%d of look A against the things of look B: %s%s" % (
            i + 1, ", ".join("%.2f" % c for c in cost[i]),
            " -> it is thing %d of look B" % (pairs[i] + 1) if i in pairs else " -> not found again"))

    print("\n2. and 3. the rotation from look A to look B, and the lean")
    rows, answers = [], {}
    for i, j in pairs.items():
        a, b = first[i]["points"], now[j]["points"]
        moved = np.linalg.norm(middle(a) - middle(b))
        print("   can_%d: %d points then, %d now; height %.1f cm then, %.1f cm now" % (
            i + 1, len(a), len(b), 100 * np.ptp(a[:, 2]), 100 * np.ptp(b[:, 2])))
        rotation, gap = fit(a, b, print)
        lean = lean_degrees(rotation)
        state = "LYING DOWN" if lean > FALLEN else "leaning" if lean > 12 else "standing"
        text = "moved %.0f cm, leans %.0f degrees (fit to %.1f mm): %s" % (100 * moved, lean, 1000 * gap, state)
        print("      -> can_%d at %s: %s" % (i + 1, middle(b).round(3).tolist(), text))
        rows.append(("can_%d" % (i + 1), a, b, rotation, text))
        answers["can_%d" % (i + 1)] = (middle(b), lean)
    draw(rows).save(os.path.join(DATA, "01d_fit.jpg"), quality=90)

    print("\nfor comparison, the simulator's own answer for look B (not used above):")
    truth = json.load(open(os.path.join(DATA, "truth.json")))["look_b"]
    for name, (at, lean) in answers.items():
        real = min(truth, key=lambda n: np.linalg.norm(np.array(truth[n]["position"])[:2] - at[:2]))
        off = np.linalg.norm(np.array(truth[real]["position"]) - at)
        print("   %s is %s: simulator says at %s, leaning %.0f degrees; the cameras' middle is %.1f cm from it, the lean %.0f degrees off" % (
            name, real, truth[real]["position"], truth[real]["leans_degrees"], 100 * off, abs(truth[real]["leans_degrees"] - lean)))
    print("saved 01d_fit.jpg in", os.path.normpath(DATA))


if __name__ == "__main__":
    main()
