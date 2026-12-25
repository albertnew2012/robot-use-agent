"""The toy airplane as a depth camera above the table measures it. No simulator state: colours, depth, the
camera's calibration and the parts' drawings (plane_parts.py).

    measure(view)  ->  {"objects": {name: where ...}, "assembled": {...}, "steps": {...}}

view is what PlaneWorld.top_view() gives: rgb, depth along the camera's axis, lens matrix, camera position and turn.
The arm has to be out of the picture (robot_server.sight swings it aside first); what the gripper holds is not seen.

How it goes:
  1. Every pixel becomes a point in the world (x, y, z above the table).
  2. Points are sorted by colour: blue = body, red = wheel base or top wing (told apart by height), teal = drill,
     grey = screws, wood = rack and stand, white = ridges, fin and the wing's knob, orange = the nose.
  3. Each part is measured: where its top is, how level it lies, which way it points.
  4. The steps' goals are the same conditions the simulator checks, with heights and distances taken from the
     drawings: a seated body's top is at 77 mm, a seated wing's at 89 mm, a screw's head stands 20 mm above the part it
     goes through before tightening and 10 mm after.
"""
import math

import numpy as np
from scipy import ndimage

import plane_parts as P

TABLE = ((0.18, 0.80), (-0.48, 0.48))  # the part of the table that is looked at: x and y in metres
BODY_SEATED = P.BODY_ON_BASE[2] + P.BODY_TOP  # 0.077: height of the body's top when it is in the tray
HEAD = P.SCREW_HEAD_TOP - P.SCREW_SHAFT  # 0.020: collar and head, what stands out of a hole before tightening
DRILL_HOME = P.STAND_TOP - P.DRILL_BIT + P.DRILL_TOP  # 0.135: the drill's top when it stands in its stand


def points(view):
    """World coordinates of every pixel, as an array (rows, columns, 3)."""
    depth, K = np.asarray(view["depth"], dtype=float), np.asarray(view["K"], dtype=float)
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    return cam @ np.asarray(view["rot"], dtype=float).T + np.asarray(view["pos"], dtype=float)


def colours(rgb):
    """Hue in degrees, saturation and value of every pixel."""
    c = np.asarray(rgb, dtype=float) / 255.0
    hi, lo = c.max(-1), c.min(-1)
    span = np.where(hi - lo > 1e-6, hi - lo, 1.0)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    hue = np.where(hi == r, ((g - b) / span) % 6, np.where(hi == g, (b - r) / span + 2, (r - g) / span + 4)) * 60
    return hue, np.where(hi > 1e-6, (hi - lo) / np.maximum(hi, 1e-6), 0.0), hi


def masks(view):
    """Which pixels show which colour, among the pixels that stand above the table inside the looked-at area.
    The colours are the ones the renderer gives under this scene's light, read off sample pictures: the red parts
    come out at hue 352, the blue body at 192 to 198, the teal drill at 180, the wood at 41 and pale; white parts
    and the grey screws both come out nearly white, so "pale" covers both and they are told apart by place."""
    xyz = points(view)
    hue, sat, val = colours(view["rgb"])
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    up = (z > 0.006) & (z < 0.20) & (x > TABLE[0][0]) & (x < TABLE[0][1]) & (y > TABLE[1][0]) & (y < TABLE[1][1])
    out = dict(red=up & ((hue > 338) | (hue < 8)) & (sat > 0.30), blue=up & (hue >= 187) & (hue < 216) & (sat > 0.25),
               teal=up & (hue >= 168) & (hue < 187) & (sat > 0.60), wood=up & (hue > 28) & (hue < 52) & (sat > 0.06) & (sat < 0.55),
               pale=up & (sat < 0.06) & (val > 0.55))
    return xyz, out


def shape(pts):
    """Of a patch of points seen from above: middle, long axis (unit, in x-y), length along it, width across it,
    height of its top, and how far its top is from level (degrees)."""
    xy, z = pts[:, :2], pts[:, 2]
    mean = xy.mean(0)
    w, vec = np.linalg.eigh(np.cov((xy - mean).T) if len(xy) > 2 else np.eye(2))
    axis = vec[:, 1]
    along, across = (xy - mean) @ axis, (xy - mean) @ vec[:, 0]
    a0, a1, c0, c1 = np.percentile(along, 1), np.percentile(along, 99), np.percentile(across, 1), np.percentile(across, 99)
    middle = mean + axis * (a0 + a1) / 2 + vec[:, 0] * (c0 + c1) / 2
    top = float(np.median(z))
    flat = pts[np.abs(z - top) < 0.005]
    tilt = 0.0
    if len(flat) > 20:
        A = np.c_[flat[:, :2] - flat[:, :2].mean(0), np.ones(len(flat))]
        slope = np.linalg.lstsq(A, flat[:, 2], rcond=None)[0][:2]
        tilt = math.degrees(math.atan(float(np.linalg.norm(slope))))
    return dict(middle=middle, axis=axis, length=float(a1 - a0), width=float(c1 - c0), top=top, tilt=tilt, n=len(pts))


def patches(mask, xyz, least=10):
    """The connected patches of a mask, largest first, each as its points."""
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    out = [xyz[labels == i] for i in range(1, n + 1)]
    return sorted([p for p in out if len(p) >= least], key=len, reverse=True)


def in_frame(xy, origin, axis):
    """Points in a part's own frame: along its axis and to its left."""
    rel = xy - origin
    return rel @ axis, rel @ np.array([-axis[1], axis[0]])


def measure(view):
    xyz, m = masks(view)
    z = xyz[..., 2]
    seen, notes = {}, []
    at = lambda p: [round(float(p[0]), 3), round(float(p[1]), 3)]  # noqa: E731
    explained = np.zeros(z.shape, dtype=bool)  # pale pixels that are a part's own white: ridges, fin, knob, stripes

    # ---- body: the blue plate, 180 x 50 mm, top 45 mm above its underside ----
    body = None
    blue = xyz[m["blue"]]
    if len(blue) > 150:
        body = shape(blue)
        # which end is the tail: the white fin stands there, 30 mm above the plate
        s, side = in_frame(xyz[..., :2], body["middle"], body["axis"])
        fin = m["pale"] & (z > body["top"] + 0.022) & (np.abs(s) > 0.066) & (np.abs(s) < 0.105) & (np.abs(side) < 0.012)
        body["nose_known"] = int(fin.sum()) > 6
        if body["nose_known"] and np.median(s[fin]) > 0:
            body["axis"] = -body["axis"]
        body["origin"] = body["middle"] + body["axis"] * 0.010  # the plate runs from -100 to +80 mm in the body's frame
        bx, by = in_frame(xyz[..., :2], body["origin"], body["axis"])
        body["bx"], body["by"] = bx, by
        on_body = (bx > -0.106) & (bx < 0.086) & (np.abs(by) < 0.031)
        explained |= m["pale"] & on_body & (bx < -0.072)  # fin
        explained |= m["pale"] & on_body & ((np.abs(bx + 0.010) < 0.008) | (np.abs(bx - 0.066) < 0.008)) & (z < body["top"] + 0.012)  # ridges
        seated = abs(body["top"] - BODY_SEATED) < 0.004 and body["tilt"] < 4.0
        if seated:
            where = "in the tray of the wheel base"
        elif abs(body["top"] - P.BODY_TOP) < 0.004 and body["tilt"] < 4.0:
            where = "on the table"
        else:
            where = "not lying level: on the wheel base but not down in its tray, or leaning on something"
        body["seated"] = seated
        seen["body"] = dict(where=where, position=at(body["middle"]), top_mm=round(1000 * body["top"]), tilt_degrees=round(body["tilt"]))
    else:
        seen["body"] = dict(where="not seen from above (in the gripper, or hidden)")

    # ---- red: the wheel base (tops at 32 to 40 mm) and the top wing (12 mm thick: on the table or on the body) ----
    base = xyz[m["red"] & (z > 0.017) & (z < 0.046)]
    if len(base) > 100:
        seen["wheel_base"] = dict(where="on the table", position=at(np.median(base[:, :2], 0)))
    wing = None
    low, high = xyz[m["red"] & (z <= 0.017)], xyz[m["red"] & (z >= 0.050)]
    part = high if len(high) > 150 else low
    if len(part) > 150:
        wing = shape(part)
        chord = np.array([-wing["axis"][1], wing["axis"][0]])  # across the span
        wx, wy = in_frame(xyz[..., :2], wing["middle"], chord)
        knob = m["pale"] & (z > wing["top"] + 0.010) & (z < wing["top"] + 0.030) & (np.abs(wx) < 0.030) & (np.abs(wy) < 0.014)
        wing["knob_seen"] = int(knob.sum()) > 6
        if wing["knob_seen"] and np.median(wx[knob]) > 0:  # the knob is 14 mm toward the tail from the wing's middle
            chord, wx, wy = -chord, -wx, -wy
        wing["chord"] = chord
        explained |= m["pale"] & (np.abs(wx + 0.014) < 0.014) & (np.abs(wy) < 0.013) & (z > wing["top"] + 0.004)  # knob
        explained |= m["pale"] & (np.abs(wx) < 0.034) & (np.abs(wy) > 0.100) & (np.abs(wy) < 0.134) & (np.abs(z - wing["top"]) < 0.004)  # stripes
        on_table = part is low
        where = "on the table"
        wing["seated"] = wing["backwards"] = False
        if not on_table and body is not None:
            x, y = in_frame(wing["middle"][None], body["origin"], body["axis"])
            x, y = float(x[0]), float(y[0])
            turn = math.degrees(math.acos(min(1.0, abs(float(chord @ body["axis"])))))
            level = abs(wing["top"] - (body["top"] + P.WING_THICK)) < 0.004 and wing["tilt"] < 4.0
            fits = level and abs(x - P.WING_ON_BODY[0]) < 0.006 and abs(y) < 0.008 and turn < 8.0
            toward_nose = float(chord @ body["axis"]) > 0
            wing["seated"] = bool(fits and toward_nose and wing["knob_seen"] and body["seated"])
            wing["backwards"] = bool(fits and not toward_nose and wing["knob_seen"])
            where = ("on the body between the ridges, hole toward the nose" if wing["seated"] else
                     "on the body but BACKWARDS: its hole is toward the tail" if wing["backwards"] else
                     "on the body between the ridges, but the body is not in its tray" if fits and toward_nose else
                     "on the airplane but not down between the ridges")
        elif not on_table:
            where = "above the table, not lying on it"
        seen["top_wing"] = dict(where=where, position=at(wing["middle"]), top_mm=round(1000 * wing["top"]), tilt_degrees=round(wing["tilt"]))
    else:
        seen["top_wing"] = dict(where="not seen from above (in the gripper, or hidden)")

    # ---- wood: the rack (130 x 44 mm) and the drill's stand (64 x 64 mm) ----
    rack = stand = None
    for patch in patches(m["wood"] & (z > 0.02), xyz, 60):
        s = shape(patch)
        if s["length"] > 0.10 and rack is None:
            rack = s
        elif s["length"] <= 0.10 and stand is None:
            stand = s

    # ---- drill: the teal block, top at 135 mm when it stands in its stand ----
    teal = xyz[m["teal"]]
    drill_home = False
    if len(teal) > 25:
        top, mid = float(np.percentile(teal[:, 2], 90)), np.median(teal[:, :2], 0)
        upright = top > 0.10
        drill_home = bool(upright and stand is not None and np.linalg.norm(mid - stand["middle"]) < 0.014 and abs(top - DRILL_HOME) < 0.008)
        where = "in the drill stand" if drill_home else "standing upright, not in its stand" if upright else "lying down"
        seen["drill"] = dict(where=where, position=at(mid), top_mm=round(1000 * top))
    else:
        seen["drill"] = dict(where="not seen from above (in the gripper, or hidden)")

    # ---- screws in the holes: a pale head, 18 mm square, right over a hole of the body ----
    in_hole, screws = {}, []
    if body is not None:
        for name, (hx, hy) in P.HOLES.items():
            host = body["top"] + (P.WING_THICK if name == "wing" and wing is not None and wing["seated"] else 0.0)
            over = m["pale"] & (np.hypot(body["bx"] - hx, body["by"] - hy) < 0.0065) & (z > host + 0.004) & (z < host + 0.030)
            if int(over.sum()) < 12:
                continue
            up = float(np.percentile(z[over], 80)) - host - (HEAD - P.SCREW_SINK)  # 0 when tightened, 10 mm when only put in
            head = m["pale"] & (np.hypot(body["bx"] - hx, body["by"] - hy) < 0.016) & (np.abs(z - z[over].max()) < 0.006)
            explained |= head
            if not -0.004 < up < 0.016:
                continue
            tight = up < 0.005
            in_hole[name] = dict(tight=tight, up=up)
            where = "in the %s hole, %s" % (name, "tightened" if tight else "not tightened: its head stands %d mm high" % round(1000 * up))
            screws.append(dict(where=where, position=at(xyz[over][:, :2].mean(0)), top_mm=round(1000 * float(z[over].max()))))

    # ---- the other screws: pale patches that are no part's own white ----
    for patch in patches(m["pale"] & ~explained, xyz, 12):
        s = shape(patch)
        top = float(np.percentile(patch[:, 2], 90))
        mid = patch[patch[:, 2] > top - 0.006][:, :2].mean(0)
        if s["length"] > 0.12 or s["width"] > 0.05:
            continue  # too large for a screw
        if rack is not None and np.linalg.norm(mid - rack["middle"]) < 0.075 and abs(top - (P.RACK_TOP + HEAD)) < 0.008:
            where = "in the screw rack"
        elif s["length"] < 0.035 and top > 0.060:
            where = "standing upright, not in a hole and not in the rack"
        else:
            where = "lying down"
        screws.append(dict(where=where, position=at(mid), top_mm=round(1000 * top)))
    seen["screws"] = sorted(screws, key=lambda s: s["where"])
    if len(screws) != 4:
        notes.append("%d screws seen, of 4: one in the gripper or hidden counts as not seen" % len(screws))

    tail, wng = in_hole.get("tail"), in_hole.get("wing")
    body_ok = bool(body is not None and body["seated"])
    wing_ok = bool(wing is not None and wing.get("seated"))
    assembled = dict(body_in_tray=body_ok, tail_screw_in=bool(tail), tail_screw_tight=bool(tail and tail["tight"]),
                     wing_on_body=wing_ok, wing_screw_in=bool(wng), wing_screw_tight=bool(wng and wng["tight"]),
                     drill_in_stand=drill_home)
    steps = dict(body=body_ok, tail_screw=bool(tail), tail_tight=assembled["tail_screw_tight"],
                 tail_drill=assembled["tail_screw_tight"] and drill_home, wing=wing_ok, wing_screw=bool(wng),
                 wing_tight=assembled["wing_screw_tight"], wing_drill=assembled["wing_screw_tight"] and drill_home)
    return dict(objects=seen, assembled=assembled, steps=steps, notes=notes)
