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
     drawings, each part against the one below it: a seated body's top is 45 mm above the wheel base's deck, a
     seated wing's 12 mm above the body's, a screw's head stands 20 mm above the part it goes through before
     tightening and 10 mm after. (Heights above the table would do while the wheel base lies flat; it does not
     when a screw has got under it.)
"""
import math

import numpy as np
from scipy import ndimage

import plane_parts as P

TABLE = ((0.18, 0.80), (-0.48, 0.48))  # the part of the table that is looked at: x and y in metres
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


def level(pts, first=0.006, keep=0.003):
    """The flat top of a patch as a plane: fitted to the points near the patch's median height, then once more to
    the points within 3 mm of that fit, so that what stands on the patch or hangs over its edge is left out.
    Returns (height at an x-y point, as a function; tilt in degrees; unit normal)."""
    z0 = float(np.median(pts[:, 2]))
    use, mid = pts[np.abs(pts[:, 2] - z0) < first], pts[:, :2].mean(0)
    coef = np.array([0.0, 0.0, z0])
    for _ in range(2):
        if len(use) < 20:
            break
        coef = np.linalg.lstsq(np.c_[use[:, :2] - mid, np.ones(len(use))], use[:, 2], rcond=None)[0]
        fit = (pts[:, :2] - mid) @ coef[:2] + coef[2]
        use = pts[np.abs(pts[:, 2] - fit) < keep]
    normal = np.array([-coef[0], -coef[1], 1.0]) / np.linalg.norm([coef[0], coef[1], 1.0])
    return (lambda xy: (np.asarray(xy, dtype=float) - mid) @ coef[:2] + coef[2]), math.degrees(math.acos(normal[2])), normal


def between(n1, n2):
    """The angle between two planes, in degrees."""
    return math.degrees(math.acos(float(np.clip(n1 @ n2, -1, 1))))


def deck_of(pts, mask, xyz):
    """The wheel base's deck (the top of its keel and lower wing, 32 mm above its underside) as a plane, from the
    red points at its height. Two levels show from above: the deck, and the tray's rim 8 mm higher. With the body
    and the top wing on, the deck is all but hidden and the rim is what is seen; the deck is then 8 mm below it."""
    mid = pts[:, :2].mean(0)
    A = np.c_[pts[:, :2] - mid, np.ones(len(pts))]
    coef = np.linalg.lstsq(A, pts[:, 2], rcond=None)[0]  # through both levels: right about the tilt
    off = pts[:, 2] - A @ coef
    lo, hi = np.percentile(off, 15), np.percentile(off, 85)
    for _ in range(8):  # two heights, by sorting every point to the nearer one
        upper = np.abs(off - hi) < np.abs(off - lo)
        if upper.all() or not upper.any():
            break
        lo, hi = off[~upper].mean(), off[upper].mean()
    if 0.005 < hi - lo < 0.011:  # deck and rim both seen
        use, drop = (pts[~upper], 0.0) if (~upper).sum() >= 60 else (pts[upper], 0.008)
        rim = pts[upper]
    else:  # one level: the deck if it shows as broad patches, the rim if as a frame 6 mm wide
        broad = xyz[ndimage.binary_erosion(mask, structure=np.ones((3, 3)), iterations=2)]
        use, drop = (pts, 0.0) if len(broad) >= 60 else (pts, 0.008)
        rim = None if len(broad) >= 60 else pts
    height, tilt, normal = level(use, first=0.004)
    return (lambda p: height(p) - drop), tilt, normal, rim


def shape(pts):
    """Of a patch of points seen from above: middle, long axis (unit, in x-y), length along it, width across it,
    its flat top as a plane (height at a point, tilt, normal) and the top's height at the middle."""
    xy = pts[:, :2]
    mean = xy.mean(0)
    w, vec = np.linalg.eigh(np.cov((xy - mean).T) if len(xy) > 2 else np.eye(2))
    axis = vec[:, 1]
    along, across = (xy - mean) @ axis, (xy - mean) @ vec[:, 0]
    a0, a1, c0, c1 = np.percentile(along, 1), np.percentile(along, 99), np.percentile(across, 1), np.percentile(across, 99)
    middle = mean + axis * (a0 + a1) / 2 + vec[:, 0] * (c0 + c1) / 2
    height, tilt, normal = level(pts)
    return dict(middle=middle, axis=axis, length=float(a1 - a0), width=float(c1 - c0), height=height, top=float(height(middle)),
                tilt=tilt, normal=normal, n=len(pts))


def patches(mask, xyz, least=10):
    """The connected patches of a mask, largest first, each as its points."""
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    out = [xyz[labels == i] for i in range(1, n + 1)]
    return sorted([p for p in out if len(p) >= least], key=len, reverse=True)


def in_frame(xy, origin, axis):
    """Points in a part's own frame: along its axis and to its left."""
    rel = xy - origin
    return rel @ axis, rel @ np.array([-axis[1], axis[0]])


def measure(view, smooth=0):
    """smooth: side of a median filter run over the depth picture first (0: none), for a camera with noise."""
    if smooth:
        view = dict(view, depth=ndimage.median_filter(np.asarray(view["depth"]), size=int(smooth)))
    xyz, m = masks(view)
    xy, z = xyz[..., :2], xyz[..., 2]
    seen, notes = {}, []
    at = lambda p: [round(float(p[0]), 3), round(float(p[1]), 3)]  # noqa: E731
    explained = np.zeros(z.shape, dtype=bool)  # pale pixels that are a part's own white: ridges, fin, knob, stripes

    # ---- wheel base: red, its deck (keel and lower wing) 32 mm above its underside; the tray's rim 8 mm more ----
    base = None
    low_mask = m["red"] & (z > 0.017) & (z < 0.054)
    low_red = xyz[low_mask]
    if len(low_red) > 100:
        deck, tilt, normal, rim = deck_of(low_red, low_mask, xyz)
        base = dict(deck=deck, tilt=tilt, normal=normal, middle=np.median(low_red[:, :2], 0), rim=rim)
        flat = abs(float(deck(base["middle"])) - 0.032) < 0.003 and tilt < 1.5
        seen["wheel_base"] = dict(where="on the table" if flat else "on the table but not flat: something is under it",
                                  position=at(base["middle"]), tilt_degrees=round(tilt))
    else:
        seen["wheel_base"] = dict(where="not seen from above (hidden)")

    # ---- body: the blue plate, 180 x 50 mm, top 45 mm above its underside ----
    body = None
    blue = xyz[m["blue"]]
    if len(blue) > 150:
        body = shape(blue)
        over_body = z - body["height"](xy)  # of every pixel: how far above the body's top
        # which end is the tail: the white fin stands there, 30 mm above the plate
        s, side = in_frame(xy, body["middle"], body["axis"])
        fin = m["pale"] & (over_body > 0.022) & (np.abs(s) > 0.066) & (np.abs(s) < 0.105) & (np.abs(side) < 0.012)
        body["nose_known"] = int(fin.sum()) > 6
        if body["nose_known"] and np.median(s[fin]) > 0:
            body["axis"] = -body["axis"]
        body["origin"] = body["middle"] + body["axis"] * 0.010  # the plate runs from -100 to +80 mm in the body's frame
        bx, by = in_frame(xy, body["origin"], body["axis"])
        body["bx"], body["by"], body["over"] = bx, by, over_body
        on_body = (bx > -0.106) & (bx < 0.086) & (np.abs(by) < 0.031)
        explained |= m["pale"] & on_body & (bx < -0.072)  # fin
        explained |= m["pale"] & on_body & ((np.abs(bx + 0.010) < 0.008) | (np.abs(bx - 0.066) < 0.008)) & (over_body < 0.012)  # ridges
        over_base = base is not None and np.linalg.norm(body["middle"] - base["middle"]) < 0.10
        # Level on the rim it would be 8 mm too high. The simulator's own check passes a body that is down at its
        # middle and 2 to 3 degrees off level (one end on something), so 6 mm and 4 degrees here. That alone also
        # passes a body that lies 20 mm along the tray with its nose up on the end of the rim (seen in an agent
        # run), so the body's middle must also be over the tray's middle: the rim is a frame around the tray,
        # as long as the body and 20 mm wider, and it shows on both sides of a body that sits in it.
        # (Not once the top wing is on: it hides the middle of the rim. By then the body has been judged.)
        centred = True
        wing_up = int((m["red"] & (z >= 0.054)).sum()) > 150
        if over_base and not wing_up and base["rim"] is not None and len(base["rim"]) >= 60:
            along, across = in_frame(base["rim"][:, :2], body["middle"], body["axis"])
            off = [(np.percentile(v, 1) + np.percentile(v, 99)) / 2 for v in (along, across)]
            centred = abs(off[0]) < 0.013 and abs(off[1]) < 0.008  # what the rim shows of itself varies by a few mm
            body["off_tray"] = off
        down = bool(over_base and abs(body["top"] - float(base["deck"](body["middle"])) - P.BODY_TOP) < 0.006 and
                    between(body["normal"], base["normal"]) < 4.0)
        body["down"], body["centred"] = down, centred
        seated = down and centred
        if seated:
            where = "in the tray of the wheel base"
        elif abs(body["top"] - P.BODY_TOP) < 0.004 and body["tilt"] < 4.0:
            where = "on the table"
        elif over_base:
            where = "on the wheel base but not down in its tray: its top is %d mm too high and %d degrees off level" % (
                round(1000 * (body["top"] - float(base["deck"](body["middle"])) - P.BODY_TOP)), round(between(body["normal"], base["normal"])))
            if not centred:
                where += ", and it lies %d mm off the tray's middle" % round(1000 * float(np.hypot(*body["off_tray"])))
        else:
            where = "not lying flat: it leans on something"
        body["seated"] = seated
        seen["body"] = dict(where=where, position=at(body["middle"]), top_mm=round(1000 * body["top"]), tilt_degrees=round(body["tilt"]))
    else:
        seen["body"] = dict(where="not seen from above (in the gripper, or hidden)")

    # ---- top wing: red, 12 mm thick: lying on the table, or higher up on the airplane ----
    wing = None
    low, high = xyz[m["red"] & (z <= 0.017)], xyz[m["red"] & (z >= 0.054)]
    part = high if len(high) > 150 else low
    if len(part) > 150:
        wing = shape(part)
        over_wing = z - wing["height"](xy)
        chord = np.array([-wing["axis"][1], wing["axis"][0]])  # across the span
        wx, wy = in_frame(xy, wing["middle"], chord)
        knob = m["pale"] & (over_wing > 0.010) & (over_wing < 0.030) & (np.abs(wx) < 0.030) & (np.abs(wy) < 0.014)
        wing["knob_seen"] = int(knob.sum()) > 6
        if wing["knob_seen"] and np.median(wx[knob]) > 0:  # the knob is 14 mm toward the tail from the wing's middle
            chord, wx, wy = -chord, -wx, -wy
        wing["chord"] = chord
        explained |= m["pale"] & (np.abs(wx + 0.014) < 0.014) & (np.abs(wy) < 0.013) & (over_wing > 0.004)  # knob
        explained |= m["pale"] & (np.abs(wx) < 0.034) & (np.abs(wy) > 0.100) & (np.abs(wy) < 0.134) & (np.abs(over_wing) < 0.004)  # stripes
        on_table = part is low
        where = "on the table"
        wing["seated"] = wing["backwards"] = False
        if not on_table and body is not None:
            x, y = in_frame(wing["middle"][None], body["origin"], body["axis"])
            x, y = float(x[0]), float(y[0])
            turn = math.degrees(math.acos(min(1.0, abs(float(chord @ body["axis"])))))
            flat = abs(wing["top"] - float(body["height"](wing["middle"])) - P.WING_THICK) < 0.004 and between(wing["normal"], body["normal"]) < 4.0
            fits = flat and abs(x - P.WING_ON_BODY[0]) < 0.006 and abs(y) < 0.008 and turn < 8.0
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

    # ---- screws in the holes: a pale head, 18 mm square, standing right over a hole of the body ----
    in_hole, screws = {}, []
    if body is not None:
        for name, (hx, hy) in P.HOLES.items():  # the tail hole first
            # A tightened screw in the tail hole goes through the body into the wheel base: the body is then in its tray
            # whatever the rim seems to say. (Seen: a top wing lying across the rim hid half of it, the body was called
            # "75 mm off the tray's middle", and the agent set about dragging a body that was screwed down.)
            if name == "wing" and body["down"] and not body["seated"] and in_hole.get("tail", {}).get("tight"):
                body["seated"] = True
                seen["body"]["where"] = "in the tray of the wheel base"
                if wing is not None and not wing["seated"] and seen["top_wing"]["where"].endswith("but the body is not in its tray"):
                    wing["seated"] = True
                    seen["top_wing"]["where"] = "on the body between the ridges, hole toward the nose"
            through_wing = name == "wing" and wing is not None and wing["seated"]
            over = over_wing if through_wing else body["over"]  # height above the part the screw goes through
            far = np.hypot(body["bx"] - hx, body["by"] - hy)
            head = m["pale"] & ~explained & (far < 0.0065) & (over > 0.004) & (over < 0.030)
            if int(head.sum()) < 12:
                continue
            around = xyz[m["pale"] & ~explained & (far < 0.045) & (over > 0.004) & (over < 0.030)]
            if shape(around)["length"] > 0.032:
                continue  # longer than a head: a screw that lies across the hole
            up = float(np.percentile(over[head], 80)) - (HEAD - P.SCREW_SINK)  # 0 when tightened, 10 mm when only put in
            explained |= m["pale"] & (far < 0.016) & (over > 0.004) & (over < 0.030)
            if not -0.004 < up < 0.016:
                continue
            tight = up < 0.005
            in_hole[name] = dict(tight=tight, up=up)
            where = "in the %s hole, %s" % (name, "tightened" if tight else "not tightened: its head stands %d mm high" % round(1000 * up))
            screws.append(dict(where=where, position=at(xyz[head][:, :2].mean(0)), top_mm=round(1000 * float(z[head].max()))))

    # ---- the other screws: pale patches that are no part's own white ----
    for patch in patches(m["pale"] & ~explained, xyz, 12):
        s = shape(patch)
        top, foot = float(np.percentile(patch[:, 2], 90)), float(np.percentile(patch[:, 2], 5))
        mid = patch[patch[:, 2] > top - 0.006][:, :2].mean(0)
        if s["length"] > 0.12 or s["width"] > 0.05:
            continue  # too large for a screw
        standing = s["length"] < 0.035 and top - foot < 0.012  # from above a standing screw shows only its head
        on = "the table"
        if body is not None:
            sx, sy = in_frame(mid[None], body["origin"], body["axis"])
            if -0.106 < float(sx[0]) < 0.086 and abs(float(sy[0])) < 0.035 and top > float(body["height"](mid)) + 0.004:
                on = "the airplane"
        if on == "the table" and base is not None and np.linalg.norm(mid - base["middle"]) < 0.13 and foot > 0.024:
            on = "the wheel base, where the body goes" if body is None or not body["seated"] else "the airplane"
        if rack is not None and np.linalg.norm(mid - rack["middle"]) < 0.075 and abs(top - (P.RACK_TOP + HEAD)) < 0.008:
            where = "in the screw rack"
        elif standing and top > 0.060:
            where = "standing upright on %s, not in a hole and not in the rack" % on
        else:
            where = "lying down on %s" % on
        screws.append(dict(where=where, position=at(mid), top_mm=round(1000 * top)))
    seen["screws"] = sorted(screws, key=lambda s: s["where"])
    if len(screws) != 4:
        notes.append("%d screws seen, of 4: one in the gripper or hidden under a part counts as not seen" % len(screws))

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
