"""Code-as-policy programs: short scripts over the robot's primitives, started by the agent with one call.

Each takes the Robot first and returns a dict with "ok" and what happened. Python 3.8.
"""
import math

import numpy as np


class Failed(Exception):
    pass


def _where(robot, name):
    return np.array(robot.locate(name)["position"])


def _eef(robot):
    return np.array(robot.status()["eef_position"])


def _go(robot, xyz, quat=None, within=0.01):
    if quat is None:
        quat = robot._on_sim(lambda: robot.world.hand_quat())
    return robot._primitive("move", 12.0, target=[float(v) for v in xyz], quat=quat, within=within)


def _reach(robot, name):
    """Distance from hand to object. It stays the same for as long as the object is held."""
    return float(np.linalg.norm(_eef(robot) - _where(robot, name)))


def _held(robot, name, reach):
    if getattr(robot.world, "hold", None) and robot.status()["gripper_width"] < robot.world.empty_width:
        return False  # cameras cannot follow it in the hand; an empty gripper can be felt
    return abs(_reach(robot, name) - reach) < 0.035


def _objects(robot, but=()):
    return {n: _where(robot, n) for n in robot.objects() if n not in but}


def _rise(robot, name=None):
    """Straight up to a height at which nothing on the table is hit."""
    x, y, z = _eef(robot)
    return _go(robot, (x, y, max(z, robot.world.start_position[2] + (0.05 if name else 0.0))))


def _grasp(robot, name, allow=None):
    """Grasp an object from above, as its shape allows, and lift it. Returns the distance hand to object."""
    world = robot.world
    reach = _reach(robot, name)
    if world.empty_width <= robot.status()["gripper_width"] < 0.07 and reach < 0.16:
        _rise(robot, name)
        if _held(robot, name, reach):
            return reach
    robot.set_gripper(False)
    _rise(robot)
    if robot._on_sim(world.joint_margin) < 0.2:  # an arm at a joint limit gets stuck: start from a good posture
        robot.home()
    far = robot._on_sim(lambda: float(np.linalg.norm(
        world.position(name)[:2] - world.base())))
    tried, tilts = [], [0.45, 0.8, 0.0] if far > 0.8 else [0.0, 0.45, 0.8]
    for tilt in tilts:  # straight down where possible; leaning outwards to reach far away
        missed_pose = []
        for _ in range(2):
            plans = robot._on_sim(lambda: world.grasp_plans(name, tilt))
            # After a miss, take a clearly different way to hold it.
            plans = [p for p in plans if all(np.linalg.norm(p["spot"] - q["spot"]) + 0.05 * abs(p["turn"] - q["turn"]) > 0.02 for q in tried)]
            plans = [p for p in plans if all(abs(p["turn"] - t) > 0.6 for t in missed_pose)]
            plans = [p for p in plans if allow is None or allow(p)]
            if not plans:
                break
            plan = plans[0]
            spot, quat = plan["spot"], plan["quat"]
            back = max(0.12, (world.start_position[2] - spot[2]) / max(-plan["way"][2], 0.3)) if tilt == 0 else 0.16
            hover = spot - plan["way"] * back
            if not robot.travel(hover, quat):
                _go(robot, (_eef(robot)[0], _eef(robot)[1], max(hover[2], _eef(robot)[2])), quat)
            _go(robot, hover, quat, 0.005)
            if np.linalg.norm(_eef(robot) - hover) > 0.03:  # the arm cannot take that pose
                missed_pose.append(plan["turn"])
                robot.home()
                continue
            tried.append(plan)
            _go(robot, spot, quat, 0.005)
            off = np.linalg.norm(_eef(robot) - spot)
            width = robot.set_gripper(True)["gripper_width"]
            if width >= world.empty_width:
                robot._on_sim(lambda: world.attach(name))
            reach = _reach(robot, name)
            _go(robot, hover, quat)
            _rise(robot, name)
            held = _held(robot, name, reach)
            robot._log({"grasp": name, "at": spot.round(3).tolist(), "turn": round(math.degrees(plan["turn"])),
                        "tilt": tilt, "planned_width": round(plan["width"], 3), "width": width,
                        "missed_spot_by": round(float(off), 3), "held": held})
            if held:
                if hasattr(world, "marked"):  # in the air nothing hides it: look again to know how it is held
                    robot._on_sim(world.look)
                    if not world.hold or world.things[name]["lost"]:
                        robot._log({"not_seen_in_hand": name})
                    return _reach(robot, name)
                return reach
            robot.set_gripper(False)
            robot.home()
            robot._on_sim(world.look)  # it may have moved
    spot = _where(robot, name)
    close = [n for n, p in _objects(robot, [name]).items() if np.linalg.norm(p - spot) < 0.1]
    raise Failed("could not grasp %s%s" % (name, "; in the way may be " + ", ".join(close) if close else ""))


def _clear_height(robot, name, x, y):
    """Lift a held object until its underside is above everything between here and x, y."""
    world = robot.world

    def need():
        others = world.cloud([n for n in _names(robot) if n != name], 0.01)
        mine = world.points(name)
        start = (mine[:, :2].min(0) + mine[:, :2].max(0)) / 2
        size = np.ptp(mine[:, :2], axis=0).max() / 2
        line = np.linspace(start, [x, y], 12)
        near = np.min([np.hypot(*(others[:, :2] - p).T) for p in line], axis=0) < size + 0.03
        return (others[near, 2].max() if near.any() else mine[:, 2].min()) + 0.025 - mine[:, 2].min()

    up = robot._on_sim(need)
    ex, ey, ez = _eef(robot)
    if up > 0:
        _go(robot, (ex, ey, min(ez + up, world.start_position[2] + 0.22)))


def _carry(robot, name, x, y, floor):
    """Bring a held object, upright, by a planned path to just above everything that stands where it will go."""
    world = robot.world
    if robot.arm_planner is None:
        return False
    from robosuite.utils import transform_utils as T  # the toy world runs without it

    def goal():
        quat = world.upright_quat(name)
        turn = T.quat2mat(quat) @ T.quat2mat(world.hand_quat()).T
        hand = np.array(world.obs["robot0_eef_pos"])
        body = (world.points(name) - hand) @ turn.T  # the object as it will hang from the hand
        foot = body[body[:, 2] < body[:, 2].min() + 0.02]
        middle = (foot[:, :2].min(0) + foot[:, :2].max(0)) / 2
        around = world.cloud([n for n in _names(robot) if n != name], 0.01)
        wide = np.linalg.norm(body[:, :2] - middle, axis=1).max() + 0.03
        there = around[np.hypot(around[:, 0] - x, around[:, 1] - y) < wide]
        top = max([floor, world.table_height()] + ([float(there[:, 2].max())] if len(there) else []))
        return [x - middle[0], y - middle[1], top + 0.05 - body[:, 2].min()], quat

    spot, quat = robot._on_sim(goal)
    return robot.travel(spot, quat, held=name)


def _put(robot, name, reach, x, y, floor, along=None, as_before=False):
    """Carry a held object upright to x, y, lower it until its underside is at `floor` or it is blocked, let go.
    `along` is the direction its longer side should take; `as_before` turns it the way it stood at the start."""
    world = robot.world

    def centre():
        if as_before:
            return world.position(name)[:2]
        p = world.points(name)
        return (p[:, :2].min(0) + p[:, :2].max(0)) / 2 if along is not None else world.foot(name)

    if not _carry(robot, name, x, y, floor):
        _clear_height(robot, name, x, y)
    _go(robot, _eef(robot), robot._on_sim(lambda: world.upright_quat(name)))
    if along is not None:
        axis, stretch = robot._on_sim(lambda: world.long_axis(name))
        if stretch > 1.3:
            turn = (along - axis + math.pi / 2) % math.pi - math.pi / 2
            _go(robot, _eef(robot), robot._on_sim(lambda: world.turned(world.hand_quat(), turn)))
    if as_before:
        turn = robot._on_sim(lambda: world.turn_from_start(name))
        if abs(turn) > 0.1:
            _go(robot, _eef(robot), robot._on_sim(lambda: world.turned(world.hand_quat(), turn)))
    _clear_height(robot, name, x, y)
    height = _eef(robot)[2]
    for _ in range(4):  # by where the object is, not the hand
        off = np.array([x, y]) - robot._on_sim(centre)
        if np.linalg.norm(off) < 0.004:
            break
        here = _eef(robot)
        _go(robot, (here[0] + off[0], here[1] + off[1], height), None, 0.003)
    if not _held(robot, name, reach):
        raise Failed("lost %s on the way" % name)
    here = _eef(robot)
    under = robot._on_sim(lambda: world.points(name)[:, 2].min())
    down = here[2] - (under - floor) + 0.004
    _go(robot, (here[0], here[1], down))

    def in_the_opening():
        """Already below the rim: only the fingers are in the way, and letting go drops it in."""
        walls = world.cloud([n for n in _names(robot) if n != name], 0.01)
        near = walls[np.linalg.norm(walls[:, :2] - [x, y], axis=1) < 0.09]
        return len(near) and np.percentile(near[:, 2], 95) - world.points(name)[:, 2].min() > 0.03

    if along is not None and _eef(robot)[2] > down + 0.02 and not robot._on_sim(in_the_opening):
        # Caught on an edge: lift a little, shift, try again.
        across = np.array([-math.sin(along), math.cos(along)])
        for shift in (0.006, -0.006, 0.012, -0.012, 0.018, -0.018):
            x1, y1 = here[:2] + across * shift
            _go(robot, (x1, y1, max(_eef(robot)[2] + 0.025, down + 0.09)))
            _go(robot, (x1, y1, down))
            if _eef(robot)[2] < down + 0.02 or robot._on_sim(in_the_opening):
                break
        robot._log({"caught": name, "shift": shift, "above_floor": round(float(_eef(robot)[2] - down), 3)})
    robot.set_gripper(False)
    here = _eef(robot)
    _go(robot, (here[0], here[1], here[2] + 0.12))  # clear of it before any sideways move, also on tall furniture
    _rise(robot)


def _run(robot, name, body, check=None):
    robot._on_sim(robot.world.look)
    try:
        result, ok = body(), True
        if hasattr(robot.world, "marked"):
            robot.home()  # out of the cameras' way
        robot._on_sim(robot.world.look)
        problem = check() if check else None
        if problem:
            result, ok = problem, False
    except Failed as e:
        result, ok = str(e), False
    report = robot.status()
    return dict(ok=ok, result=result, object_position=_where(robot, name).tolist(),
                lean_degrees=robot.lean_degrees(name), eef_position=report["eef_position"],
                gripper_width=report["gripper_width"], sim_time=report["sim_time"])


def _all_round(robot, name, above=-1.0):
    """Outline of a thing from above, one point per cm. Cameras may not see its back: near its foot, assume it is like
    the front."""
    p = robot._on_sim(lambda: robot.world.cloud([name], 0.01))
    p, foot = p[p[:, 2] > above][:, :2], robot._on_sim(lambda: robot.world.foot(name))[:2]
    return np.concatenate([p, 2 * foot - p[np.linalg.norm(p - foot, axis=1) < 0.05]])


def pick_and_place(robot, name, target):
    """Put an object on or into a target: another object, or a named region of a fixture."""
    found, goal = robot.locate(name), robot.locate(target)
    for answer in (found, goal):
        if "error" in answer:
            return answer
    name, target = found["name"], goal["name"]
    if _is_furniture(robot, name):
        return {"error": name + " is furniture: it cannot be picked up"}

    before = {}

    def check():
        everything = robot.scene()["objects"]
        now = everything[name]
        for n, was in before.items():  # did it knock something else off?
            new = everything.get(n)
            if n in (name, target) or not new or "handle" in n or "held" in was["on_or_in"][0]:
                continue
            if any(s.endswith(("_contain_region", "_inside")) for s in set(was["on_or_in"]) & set(new["on_or_in"])):
                continue  # still in the same basket or drawer, where it may lie as it likes
            if new["leans_degrees"] - was["leans_degrees"] > 30 or math.dist(new["position"], was["position"]) > 0.05:
                return "%s was put down, but %s was pushed away: it now is on %s and leans %d degrees" % (
                    name, n, ", ".join(new["on_or_in"]), new["leans_degrees"])
        if "not seen" in now["on_or_in"][0]:
            return "%s was let go at %s, but no camera sees it now: look at the pictures before you count it as done" % (name, target)
        if not any(spot.startswith(target) for spot in now["on_or_in"]):
            return "%s ended up on: %s, not on or in %s" % (name, ", ".join(now["on_or_in"]), target)
        inside = any(spot.endswith(("_contain_region", "_inside")) for spot in now["on_or_in"])  # in a basket it may lie as it likes
        tall = robot._on_sim(lambda: np.ptp(robot.world.points(name), axis=0).max()) > 0.1  # a flat box may lie as it falls
        if now["leans_degrees"] > 25 and not inside and tall:
            return "%s is on or in %s, but leans %d degrees" % (name, target, now["leans_degrees"])

    def body():
        world = robot.world
        before.update(robot._on_sim(getattr(world, "recall", world.describe))["objects"])
        _raise_if_fallen(robot, name)
        reach = _grasp(robot, name)
        regions = robot._on_sim(world.regions)
        inside = target if target in regions else target + "_contain_region"
        if inside in regions:
            centre, half = regions[inside]
            floor = float(centre[2] - half[2])
        else:  # onto an object
            inside = target
            surface = robot._on_sim(lambda: world.points(target))
            centre, half = (surface.min(0) + surface.max(0)) / 2, np.ptp(surface, axis=0) / 2
            x, y, z = _where(robot, target)
            near = surface[np.hypot(surface[:, 0] - x, surface[:, 1] - y) < 0.03]
            floor = float(near[:, 2].max()) if len(near) else float(surface[:, 2].max() if half[2] < 0.02 else z)
        x, y = centre[0], centre[1]
        foot = robot._on_sim(lambda: world.foot(name))
        mine = _all_round(robot, name) - foot
        others = [n for n in robot.objects() if n not in (name, target) and not n.startswith("drawer_handle")]
        around = [_all_round(robot, n, floor + 0.01) for n in others]
        around = np.concatenate(around) if around else np.zeros((0, 2))
        around = around[np.linalg.norm(around - centre[:2], axis=1) < max(half[:2]) + 0.15]
        close = len(around) and np.all(np.abs(around - centre[:2]) < half[:2] + 0.03, axis=1).any()
        if close:  # share the place: near the middle, but with room for the real outlines
            inner = np.maximum(half[:2] - (0.003 if half[2] < 0.01 else 0.015), 0)  # a flat place has no walls
            grid = [centre[:2] + inner * [a, b] for a in np.linspace(-1, 1, 9) for b in np.linspace(-1, 1, 9)]
            room = [np.min(np.linalg.norm((mine + g)[:, None] - around[None], axis=2)) for g in grid]
            x, y = max(zip(room, grid), key=lambda t: min(t[0], 0.03) - 0.1 * np.linalg.norm(t[1] - centre[:2]))[1]
        narrow = inside != target and max(half[:2]) / max(min(half[:2]), 1e-3) > 1.3 or target in regions and \
            max(half[:2]) / max(min(half[:2]), 1e-3) > 1.3
        along = (0.0 if half[0] > half[1] else math.pi / 2) if narrow else None
        _put(robot, name, reach, x, y, floor, along)
        return "let go of %s in %s; check the images" % (name, inside)

    return _run(robot, name, body, check)


def _clear_spot(robot, name, x, y, pull=0.7):
    """The free spot of the table nearest to x, y that is also well within reach."""
    world = robot.world
    size = robot._on_sim(lambda: np.ptp(world.points(name)[:, :2], axis=0).max() / 2)
    others = robot._on_sim(lambda: world.cloud([n for n in _names(robot) if n != name], 0.01))[:, :2]
    others = others[np.unique(np.round(others / 0.01).astype(int), axis=0, return_index=True)[1]]
    steps = [(x + i * 0.02, y + j * 0.02) for i in range(-14, 15) for j in range(-14, 15)]
    steps = [s for s in steps if abs(s[1]) < 0.33 and -0.32 < s[0] < 0.2]
    clear = [s for s in steps if np.hypot(others[:, 0] - s[0], others[:, 1] - s[1]).min() > size + 0.045]
    if not clear:
        raise Failed("no clear spot nearby; still holding " + name)
    hx, hy = world.start_position[:2]
    return min(clear, key=lambda s: math.hypot(s[0] - x, s[1] - y) + pull * math.hypot(s[0] - hx, s[1] - hy))


def _raise_if_fallen(robot, name):
    """Up to three tries: a slip leaves the object lying another way, which may be easier to handle."""
    for last in (False, False, True):
        if robot.lean_degrees(name) <= 50:
            return
        try:
            _raise_fallen(robot, name)
        except Failed:
            robot.set_gripper(False)
            robot.home()
            robot._on_sim(robot.world.look)
            if last:
                raise


def _raise_fallen(robot, name):
    """Stand up an object that lies on its side: grasp it from above, turn the hand level, set it down."""
    world = robot.world
    robot.home()
    top = robot._on_sim(lambda: world.lying_direction(name))
    along = robot._on_sim(lambda: world.points(name) @ top)
    # Hold it well above its foot, or the level hand would hit the table when setting it down.
    reach = _grasp(robot, name, lambda p: p["spot"] @ top - along.min() > 0.05)
    base = robot._on_sim(lambda: world.base())
    x, y = _clear_spot(robot, name, base[0] + 0.58, base[1], 0.0)  # a level hand needs room behind it
    out = math.atan2(y - base[1], x - base[0])
    for swing in (0.0, 0.6, -0.6):  # the hand may point any way that the arm can reach
        quat = robot._on_sim(lambda: world.level_quat(name, out + swing))
        height = world.start_position[2]
        _go(robot, (x, y, height), quat)
        left = robot._on_sim(lambda: float(np.linalg.norm(world.turn_to(quat))))
        if left < 0.2 and robot._on_sim(world.joint_margin) > 0.05:
            break
    robot._log({"raise": name, "swing": swing, "short_by": round(left, 2), "leans": robot.lean_degrees(name),
                "at": [round(x, 2), round(y, 2)], "held": _held(robot, name, reach)})
    if not _held(robot, name, reach):
        raise Failed("lost %s while turning it upright" % name)
    off = np.array([x, y]) - _where(robot, name)[:2]
    here = _eef(robot)
    _go(robot, (here[0] + off[0], here[1] + off[1], here[2]))
    here = _eef(robot)
    under = robot._on_sim(lambda: world.points(name)[:, 2].min())
    _go(robot, (here[0], here[1], here[2] - (under - robot._on_sim(world.table_height)) + 0.004), None, 0.004)
    before = robot.lean_degrees(name)
    robot.set_gripper(False)
    robot._log({"set_down": name, "leaned": before, "leans": robot.lean_degrees(name)})
    away = robot._on_sim(world.hand_direction)
    _go(robot, _eef(robot) - away * 0.1)
    _rise(robot)
    robot.home()
    robot._on_sim(world.look)


def stand_up(robot, name, back=True):
    """Put a leaning, fallen or misplaced object upright where it stood at the start, else on a clear spot nearby.

    A learned policy copes best with scenes like those it was trained on, so this restores the start, arm included."""
    found = robot.locate(name)
    if "error" in found:
        return found
    name = found["name"]
    if _is_furniture(robot, name):
        return {"error": name + " is furniture: it cannot be picked up, and it has not fallen over"}

    def check():
        lean = robot.lean_degrees(name)
        if lean > 20:
            return "%s does not stand: it leans %d degrees" % (name, lean)

    def body():
        world = robot.world
        _raise_if_fallen(robot, name)
        x, y, _ = _where(robot, name)
        reach = _grasp(robot, name)
        size = robot._on_sim(lambda: np.ptp(world.points(name)[:, :2], axis=0).max() / 2)
        others = robot._on_sim(lambda: world.cloud([n for n in _names(robot) if n != name], 0.01))[:, :2]
        table = robot._on_sim(world.table_height)
        room = lambda s: np.hypot(others[:, 0] - s[0], others[:, 1] - s[1]).min()
        first = world.first_position(name)
        height = robot._on_sim(lambda: world.position(name)[2] - world.points(name)[:, 2].min())
        if back and room(first[:2]) > size + 0.01 and abs(first[2] - height - table) < 0.04:
            _put(robot, name, reach, first[0], first[1], table, None, True)
            robot.home()
            return "put back where it stood at the start, arm home"
        sx, sy = _clear_spot(robot, name, x, y)
        _put(robot, name, reach, sx, sy, table)
        robot.home()
        return "set down on a clear spot, arm home"

    def body_twice():
        try:
            result = body()
            if not check():
                return result
        except Failed:
            pass
        robot.set_gripper(False)  # slipped or fell over again: once more from the new situation
        robot.home()
        robot._on_sim(robot.world.look)
        return body()

    return _run(robot, name, body_twice, check)


def _look_at_drawer(robot, name):
    robot._on_sim(robot.world.look)
    return robot._on_sim(robot.world.drawers)[name]


def _is_furniture(robot, name):
    return bool(getattr(robot.world, "things", {}).get(name, {}).get("furniture"))


def _drawer(robot, name):
    drawers = robot._on_sim(robot.world.drawers)
    fits = [n for n in drawers if name.lower().replace(" ", "_").replace("_drawer", "") in n]
    return (fits[0], drawers) if len(fits) == 1 else (None, drawers)


def _drawer_report(robot, name, ok, result):
    robot._on_sim(robot.world.look)
    levels = {n: round(d["open"], 2) for n, d in robot._on_sim(robot.world.drawers).items()}
    report = robot.status()
    return dict(ok=ok, result=result, drawers_open=levels, eef_position=report["eef_position"],
                gripper_width=report["gripper_width"], sim_time=report["sim_time"])


def _in_front(robot, d):
    """For a drawer that did not move: the things standing where the hand has to come in, as words to add."""
    across, found = np.array([-d["way"][1], d["way"][0], 0.0]), []
    for n in robot.objects():
        if n == d.get("thing") or "handle" in n or _is_furniture(robot, n):
            continue
        p = robot._on_sim(lambda: robot.world.points(n)) - d["handle"]
        out, side = p @ d["way"], p @ across
        if np.any((out > 0.01) & (out < 0.2) & (np.abs(side) < 0.07) & (np.abs(p[:, 2]) < 0.1)):
            found.append(n)
    return "; in front of it, in the way of the hand: " + ", ".join(found) if found else ""


def _reach_sideways(robot, point, way, flat, back, slant=0.0):
    """Come to `back` metres in front of a point from above, looking at it: hand level, or slanting down."""
    world = robot.world
    front = point + way * back
    hover = np.array([front[0], front[1], world.start_position[2]])
    for quat in robot._on_sim(lambda: world.facing(np.array([0, 0, -slant]) - way, flat)):  # the same reach with the hand either way round
        _go(robot, hover, quat)
        if np.linalg.norm(_eef(robot) - hover) < 0.03 and robot._on_sim(world.joint_margin) > 0.15:
            break
        robot.home()
    else:
        _go(robot, hover, quat)
    _go(robot, front, quat)
    return quat


def face_drawer(robot, name):
    """Hold the open hand in front of a drawer's handle."""
    name, drawers = _drawer(robot, name)
    robot.home()
    robot.set_gripper(False)
    _reach_sideways(robot, drawers[name]["handle"], drawers[name]["way"], False, 0.09)
    return _drawer_report(robot, name, True, "in front of the handle of " + name)


def close_drawer(robot, name):
    """Push a drawer shut with the closed fingers."""
    name, drawers = _drawer(robot, name)
    if not name:
        return {"error": "no single drawer has that name", "drawers": sorted(drawers)}
    d, world = drawers[name], robot.world
    if d["open"] < 0.015:
        return _drawer_report(robot, name, True, "%s was already shut" % name)
    robot.home()
    robot.set_gripper(True)
    low = d["handle"][2] - robot._on_sim(world.table_height) < 0.08  # a level hand would touch the table
    quat = _reach_sideways(robot, d["handle"], d["way"], True, 0.07, 1.0 if low else 0.0)
    _go(robot, d["handle"] - d["way"] * (d["open"] * d["travel"] + 0.01), quat, 0.005)
    _go(robot, _eef(robot) + d["way"] * 0.08, quat)
    robot.set_gripper(False)
    _rise(robot)
    robot.home()
    d = _look_at_drawer(robot, name)
    now, why = d["open"], _in_front(robot, d) if d["open"] >= 0.1 else ""
    return _drawer_report(robot, name, now < 0.1, "%s is now %d%% open%s" % (name, round(100 * now), why))


def open_drawer(robot, name):
    """Take a drawer by its handle and pull it open."""
    name, drawers = _drawer(robot, name)
    if not name:
        return {"error": "no single drawer has that name", "drawers": sorted(drawers)}
    world = robot.world
    blocking = [n for n, d in drawers.items() if n != name and d["open"] > 0.1]
    if blocking:
        return _drawer_report(robot, name, False, "close first, it is in the way: " + ", ".join(blocking))
    if drawers[name]["open"] > 0.9:
        return _drawer_report(robot, name, True, "%s was already open" % name)
    for back_off in (0.0, 0.008):
        d = robot._on_sim(world.drawers)[name]
        robot.home()
        robot.set_gripper(False)
        quat = _reach_sideways(robot, d["handle"], d["way"], False, 0.09)
        _go(robot, d["handle"] + d["way"] * back_off, quat, 0.005)
        robot.set_gripper(True)
        _go(robot, _eef(robot) + d["way"] * (1 - d["open"]) * d["travel"] * 1.1, quat)
        robot.set_gripper(False)
        _go(robot, _eef(robot) + d["way"] * 0.09, quat)
        _go(robot, _eef(robot) + [0, 0, 0.14], quat)  # clear of the drawer before the arm swings home
        _rise(robot)
        robot.home()
        now = _look_at_drawer(robot, name)["open"]
        if now > 0.85:
            break
    why = _in_front(robot, robot._on_sim(world.drawers)[name]) if now <= 0.85 else ""
    return _drawer_report(robot, name, now > 0.85, "%s is now %d%% open%s" % (name, round(100 * now), why))


def _names(robot):
    """Everything on the table, fixtures included, for keeping clear of it."""
    return robot.objects() + robot.world.fixtures()
