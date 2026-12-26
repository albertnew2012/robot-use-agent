"""Programs that assemble the toy airplane with moves of the hand: the CaP side of the pipeline.

They serve twice: an agent calls them to repair what the policy got wrong, and run one after the other they are
the demonstrations the policy learns from. A program only talks to a mover, which knows how to move the hand,
work the gripper and say where a part is. DirectMover steps the simulator itself; the robot server has its own.
"""
import math

import numpy as np

import plane_parts as P
from plane_world import down_quat, quat_inv, quat_mul, rotate, yaw_of, yaw_quat

TRAVEL = 0.30  # height of the fingertip point when carrying something across the table
STAGES = [  # (key, what the policy is told)
    ("body", "put the airplane body on the wheel base"),
    ("tail_screw", "put a screw in the tail hole"),
    ("tail_tight", "tighten the tail screw with the drill"),
    ("tail_drill", "put the drill back in its stand"),
    ("wing", "put the top wing on the airplane body"),
    ("wing_screw", "put a screw in the wing hole"),
    ("wing_tight", "tighten the wing screw with the drill"),
    ("wing_drill", "put the drill back in its stand"),
]
# Tightening and putting the drill back were one step at first. With the drill in the hand above its stand, a
# policy that sees one moment at a time cannot tell "just taken" from "about to go back": the only difference is
# a screw 10 mm lower, a third of a metre away. It took the drill and put it back, again and again. As two steps
# the sentence tells them apart.


WHOLE = "assemble the toy airplane"  # the one sentence for all stages


def wrap(angle, period=2 * math.pi):
    return (angle + period / 2) % period - period / 2


class DirectMover:
    """Moves the hand by stepping the world itself. For recording demonstrations and for tests."""

    def __init__(self, world):
        self.world, self.grip, self.yaw = world, -1.0, 0.0

    def pose(self, name):
        return self.world.pose(name)

    def hand(self):
        return np.array(self.world.observe()["eef_position"]), self.world.hand_quat()

    def width(self):
        return self.world.observe()["gripper_width"]

    def held(self):
        return self.world.held()

    def tight(self, hole):
        return self.world.tight(hole)

    def placed(self, name):
        return self.world.placed(name)

    def hole(self, screw):
        return self.world.hole_state(screw)[0]

    def near_seat(self, name):
        return self.world.near_seat(name)

    def move(self, target, yaw=None, seconds=10.0, within=0.004, speed=1.0, passing=False, quat=None):
        """passing: a point on the way, where it is enough to come near without settling.
        quat: any orientation of the hand, instead of pointing down with a turn of yaw."""
        w = self.world
        within, turned = (0.02, 0.2) if passing else (within, 0.03)
        self.yaw = self.yaw if yaw is None else yaw
        quat, best, since = (down_quat(self.yaw) if quat is None else np.asarray(quat, dtype=float)), 9.0, 0
        for _ in range(int(seconds * w.hz)):
            pos, _ = w._tcp()
            error, turn = np.asarray(target, dtype=float) - pos, w.turn_to(quat)
            left = np.linalg.norm(error) + 0.2 * np.linalg.norm(turn)
            if np.linalg.norm(error) < within and np.linalg.norm(turn) < turned:
                return "reached"
            best, since = (left, 0) if left < best - 0.002 else (best, since + 1)
            if since >= w.hz:
                return "blocked"
            action = np.zeros(7)
            action[:3] = np.clip(error / w.pos_scale, -speed, speed)
            action[3:6] = np.clip(turn / w.rot_scale, -1, 1)
            action[6] = self.grip
            w.step(action)
        return "timeout"

    def gripper(self, closed, seconds=0.6):
        self.grip = 1.0 if closed else -1.0
        self.wait(seconds)

    def wait(self, seconds):
        for _ in range(int(seconds * self.world.hz)):
            self.world.step(np.array([0, 0, 0, 0, 0, 0, self.grip], dtype=float))


class ServerMover:
    """The same moves through the robot server, which runs each of them as a motion of its own."""

    def __init__(self, robot):
        self.robot, self.world = robot, robot.world
        self.yaw = yaw_of(quat_mul_down(self.hand()[1]))

    def pose(self, name):
        return self.robot._on_sim(lambda: self.world.pose(name))

    def hand(self):
        return self.robot._on_sim(lambda: (np.array(self.world._tcp()[0]), self.world.hand_quat()))

    def width(self):
        return self.robot.status()["gripper_width"]

    def held(self):
        return self.robot._on_sim(self.world.held)

    def tight(self, hole):
        return self.robot._on_sim(lambda: self.world.tight(hole))

    def placed(self, name):
        return self.robot._on_sim(lambda: self.world.placed(name))

    def hole(self, screw):
        return self.robot._on_sim(lambda: self.world.hole_state(screw)[0])

    def near_seat(self, name):
        return self.robot._on_sim(lambda: self.world.near_seat(name))

    def move(self, target, yaw=None, seconds=10.0, within=0.004, speed=1.0, passing=False, quat=None):
        self.yaw = self.yaw if yaw is None else yaw
        within, turned = (0.02, 0.2) if passing else (within, 0.03)
        quat = down_quat(self.yaw) if quat is None else np.asarray(quat, dtype=float)
        report = self.robot._primitive("move", seconds, target=[float(v) for v in target], quat=quat.tolist(),
                                       within=within, turned=turned, speed=speed)
        return report["motion"]["reason"]

    def gripper(self, closed, seconds=0.6):
        self.robot._primitive("gripper", seconds, grip=1.0 if closed else -1.0)

    def wait(self, seconds):
        self.robot._primitive("gripper", seconds, grip=self.robot.grip)


def upright(pose):
    return rotate(pose[1], [0, 0, 1.0])[2] > 0.9


def lean(pose):
    """How far a part is tipped out of the upright, in degrees."""
    return math.degrees(math.acos(float(np.clip(rotate(pose[1], [0, 0, 1.0])[2], -1, 1))))


def frame(pose, offset):
    """A point given in a part's frame, in the world."""
    return pose[0] + rotate(pose[1], offset)


def wrist(yaw, place):
    """About where joint 7 stands when the down-pointing hand has this turn at this place. Zero is its middle;
    it stops at about 2.9 either way, and a hand asked to turn past that stays stuck."""
    return wrap(0.785 - (yaw - math.atan2(place[1], place[0])))


def easiest(turns, place):
    """Of several turns of the hand that serve equally, the one that leaves the wrist nearest its middle."""
    return min(turns, key=lambda g: abs(wrist(g, place)))


def hand_yaw(m):
    """The turn the hand really has (not the one it was last asked for)."""
    return yaw_of(quat_mul_down(m.hand()[1]))


def pick(m, name, turn=0.0, to=None):
    """Take hold of a part from above, where it is made to be held. Returns how it then sits in the hand.
    turn: how far the part will be turned about the vertical before it is put down, at the place `to`. Either
    finger may be on either side, and of the two ways to take hold the one is chosen that keeps the wrist away
    from its limits both here and there."""
    point, angle = P.GRASP[name]
    pose = m.pose(name)
    at = frame(pose, point)
    yaw = wrap(yaw_of(pose[1]) + math.radians(angle))
    yaw = min((yaw, wrap(yaw + math.pi)), key=lambda g: max(abs(wrist(g, at)), abs(wrist(g + turn, at if to is None else to))))
    m.gripper(False, 0.3)
    here, _ = m.hand()
    off = np.linalg.norm(here[:2] - at[:2])
    # What the hand does depends only on where it is, not on how it got there, so that a policy that sees one
    # moment at a time can learn it: right above the part it goes down; near it and higher than its top it goes
    # sideways; anywhere else it first rises to the travelling height.
    if off > 0.025:
        if off <= 0.10 and here[2] >= at[2] + (0.09 if name == "drill" else 0.05):
            m.move([at[0], at[1], here[2]], yaw, passing=True)
        else:
            if here[2] < TRAVEL - 0.03:
                m.move([here[0], here[1], TRAVEL], seconds=5, passing=True)
            m.move([at[0], at[1], TRAVEL], yaw, passing=True)
    m.move([at[0], at[1], at[2] + 0.04], yaw, within=0.006)
    stopped = m.move(at, yaw, seconds=5, within=0.002, speed=0.35)
    if stopped == "blocked" and name in ("top_wing", "drill") and m.hand()[0][2] > at[2] + 0.008:
        # A finger came down on something that lies beside the part. The wing's knob and the drill are as wide
        # one way as the other: up again, a quarter turn, and down once more.
        yaw = easiest((yaw + math.pi / 2, yaw - math.pi / 2), at)
        m.move([at[0], at[1], at[2] + 0.05], yaw, within=0.006)
        m.move(at, yaw, seconds=5, within=0.002, speed=0.35)
    m.gripper(True)
    m.move([at[0], at[1], at[2] + 0.06], yaw, seconds=4, speed=0.35, passing=True)
    m.move([at[0], at[1], TRAVEL], yaw, seconds=6, within=0.01)
    return in_hand(m, name)


def in_hand(m, name):
    """Where the part's origin is, seen from the fingertip point with the hand's turn taken out, and its turn against the hand's."""
    hand, quat = m.hand()
    pose = m.pose(name)
    g = yaw_of(quat_mul_down(quat))
    return rotate(quat_inv(yaw_quat(g)), pose[0] - hand), wrap(yaw_of(pose[1]) - g)


def quat_mul_down(quat):
    """The turn about the vertical of a hand that points down."""
    from plane_world import DOWN, quat_mul

    return quat_mul(quat, quat_inv(DOWN))


def carry_to(m, hold, position, yaw, above=0.02, last_speed=0.25, push=0.002):
    """Bring the held part to a position and turn (of the part), going down the last stretch slowly."""
    offset, turn = hold
    g = wrap(yaw - turn)
    tip = np.asarray(position, dtype=float) - rotate(yaw_quat(g), offset)
    here, _ = m.hand()
    off, turned = np.linalg.norm(here[:2] - tip[:2]), abs(wrap(hand_yaw(m) - g)) < 0.3
    # As in pick(): from right above the place straight down, from near and higher sideways, from anywhere else
    # over the top. (After pick() the hand is far and high, and this is the whole way as it always was.)
    if not (off <= 0.02 and turned and here[2] >= tip[2] + above - 0.005):
        if not (off <= 0.10 and turned and here[2] >= tip[2] + above + 0.02):
            if here[2] < TRAVEL - 0.03:
                m.move([here[0], here[1], TRAVEL], seconds=5, passing=True)
            m.move([tip[0], tip[1], TRAVEL], g, passing=True)
        m.move([tip[0], tip[1], tip[2] + above + 0.03], g, passing=True)
    m.move([tip[0], tip[1], tip[2] + above], g, within=0.002, speed=0.5)
    return m.move([tip[0], tip[1], tip[2] - push], g, seconds=4, within=0.0015, speed=last_speed), tip, g


def let_go(m, up=0.10):
    m.gripper(False)
    here, _ = m.hand()
    m.move([here[0], here[1], min(here[2] + up, TRAVEL)], seconds=4)


def place_body(m, hold):
    base = m.pose("wheel_base")
    carry_to(m, hold, frame(base, P.BODY_ON_BASE), yaw_of(base[1]))
    let_go(m)


def put_body(m):
    base = m.pose("wheel_base")
    place_body(m, pick(m, "body", wrap(yaw_of(base[1]) - yaw_of(m.pose("body")[1])), base[0]))


def place_wing(m, hold):
    body = m.pose("body")
    carry_to(m, hold, frame(body, P.WING_ON_BODY), yaw_of(body[1]))
    let_go(m)


def put_wing(m):
    body = m.pose("body")
    place_wing(m, pick(m, "top_wing", wrap(yaw_of(body[1]) - yaw_of(m.pose("top_wing")[1])), body[0]))


def free_screw(m):
    """A screw that stands upright and is in no hole of the airplane: the one nearest to the wheel base."""
    body, base = m.pose("body"), m.pose("wheel_base")
    good = []
    for s in P.SCREWS:
        pose = m.pose(s)
        rel = rotate(quat_inv(body[1]), pose[0] - body[0])
        in_hole = any(abs(rel[0] - x) < 0.006 and abs(rel[1] - y) < 0.006 for x, y in P.HOLES.values())
        if upright(pose) and not in_hole:
            good.append((np.linalg.norm(pose[0][:2] - base[0][:2]), s))
    return min(good)[1] if good else None


def hole_top(m, hole):
    """The rim of a hole in the world, and the turn of the body."""
    body = m.pose("body")
    wing = m.pose("top_wing")
    x, y = P.HOLES[hole]
    on = hole == "wing" and np.linalg.norm(rotate(quat_inv(body[1]), wing[0] - body[0]) - np.array(P.WING_ON_BODY)) < 0.012
    return frame(body, [x, y, P.BODY_TOP + (P.WING_THICK if on else 0.0)]), yaw_of(body[1])


def place_screw(m, hold, hole):
    top, yaw = hole_top(m, hole)
    # The fingers come down on the body's two sides: along the body they would meet the tail fin or the wing's knob.
    turn = hold[1] + easiest((yaw, yaw + math.pi), top)
    carry_to(m, hold, top - np.array([0.0, 0.0, P.SCREW_SHAFT]), turn, above=0.075, last_speed=0.3)
    let_go(m, 0.08)


def put_screw(m, hole):
    screw = free_screw(m)
    if screw is None:
        return "no screw stands upright outside the airplane"
    place_screw(m, pick(m, screw), hole)


def press_screw(m, hold, hole):
    """The drill, held, with its bit on the screw's head until the screw has gone down; then up again."""
    top, _ = hole_top(m, hole)
    head = top + np.array([0.0, 0.0, P.SCREW_SINK + 0.010])  # the head's top while the screw is not yet down
    here = hand_yaw(m)  # the drill is square: any quarter turn of the hand serves
    _, tip, g = carry_to(m, hold, head, hold[1] + easiest([here + k * math.pi / 2 for k in (0, 1, -1, 2)], head),
                         above=0.02, last_speed=0.2, push=0.003)
    m.wait(1.1)
    m.move([tip[0], tip[1], tip[2] - P.SCREW_SINK - 0.003], g, seconds=2.5, within=0.0015, speed=0.2)
    m.move([tip[0], tip[1], TRAVEL], g, seconds=5)


def drill_home(m):
    """The held drill back into its stand."""
    hold = in_hand(m, "drill")  # pressing may have shifted it between the fingers
    stand = m.pose("drill_stand")
    turn = hold[1] + easiest([yaw_of(stand[1]) - hold[1] + k * math.pi / 2 for k in range(4)], stand[0])
    carry_to(m, hold, frame(stand, [0.0, 0.0, P.STAND_TOP - P.DRILL_BIT]), turn, above=0.04, last_speed=0.3)
    let_go(m)


def tighten(m, hole):
    """Take the drill and tighten the screw in a hole. Ends with the drill in the hand above the screw."""
    press_screw(m, pick(m, "drill"), hole)


def drill_back(m):
    """The drill back into its stand: from the hand, or from wherever it stands."""
    if m.held() == "drill":
        return drill_home(m)
    if not m.placed("drill"):
        return put_back(m, "drill")


def approach(m, name):
    """The open gripper above a part, turned as for taking it, or above a hole."""
    if name in ("tail_hole", "wing_hole"):
        at, g = hole_top(m, name[:-5])[0], hand_yaw(m)
    elif name not in P.GRASP:  # a part the gripper never takes (the wheel base): well above its middle
        if name not in P.PARTS:
            raise ValueError("approach knows %s, tail_hole and wing_hole" % ", ".join(P.PARTS))
        at, g = np.array(m.pose(name)[0], float) + [0.0, 0.0, 0.06], hand_yaw(m)
    else:
        point, angle = P.GRASP[name]
        pose = m.pose(name)
        at = frame(pose, point) if upright(pose) else pose[0]
        g = yaw_of(pose[1]) + math.radians(angle)
        g = easiest((g, g + math.pi), at) if upright(pose) else hand_yaw(m)
    m.gripper(False, 0.3)
    here, _ = m.hand()
    if here[2] < TRAVEL - 0.03:
        m.move([here[0], here[1], TRAVEL], seconds=5)
    m.move([at[0], at[1], TRAVEL], g)
    m.move([at[0], at[1], at[2] + 0.10], g)


def free_spot(m, reach=((0.36, 0.64), (-0.30, 0.30))):
    """The point of the table that is farthest from every part."""
    parts = np.array([m.pose(n)[0][:2] for n in P.PARTS])
    xs, ys = np.meshgrid(np.linspace(*reach[0], 15), np.linspace(*reach[1], 25))
    grid = np.stack([xs.ravel(), ys.ravel()], 1)
    return grid[np.linalg.norm(grid[:, None] - parts[None], axis=2).min(1).argmax()]


def put_down(m):
    """Lay whatever is held on a free spot of the table."""
    spot = free_spot(m)
    here, _ = m.hand()
    if here[2] < TRAVEL - 0.03:
        m.move([here[0], here[1], TRAVEL], seconds=5)
    m.move([spot[0], spot[1], TRAVEL])
    m.move([spot[0], spot[1], 0.012], seconds=8, within=0.002, speed=0.3)  # stops when the thing touches the table
    let_go(m)


def put_back(m, thing):
    """A screw back into the rack, or the drill back into its stand. It has to stand upright or hang in the gripper."""
    if thing not in P.SCREWS + ("drill",):
        return "only the screws and the drill have a place to go back to"
    pose = m.pose(thing)
    hand, _ = m.hand()
    held = m.width() > 0.004 and np.linalg.norm(frame(pose, P.GRASP[thing][0]) - hand) < 0.03
    if not upright(pose):
        return "it lies on its side: this program cannot stand it up"
    if held:
        m.move([hand[0], hand[1], TRAVEL], seconds=6)
        hold = in_hand(m, thing)
    else:
        hold = pick(m, thing)
    if thing == "drill":
        home = m.pose("drill_stand")
        at = frame(home, [0.0, 0.0, P.STAND_TOP - P.DRILL_BIT])
    else:
        home = m.pose("screw_rack")
        others = [m.pose(s)[0][:2] for s in P.SCREWS if s != thing]
        holes = [frame(home, [x, 0.0, P.RACK_TOP - P.SCREW_SHAFT]) for x in P.RACK_HOLES]
        at = max(holes, key=lambda h: min(np.linalg.norm(h[:2] - o) for o in others))  # a hole no other screw is in
    same = [yaw_of(home[1]) - (hold[1] if thing == "drill" else 0.0) + k * math.pi / (2 if thing == "drill" else 1) for k in range(4)]
    turn = hold[1] + easiest(same, home[0])  # the hand's turn: along the rack's short side, or square to the cup
    carry_to(m, hold, at, turn, above=0.075 if thing != "drill" else 0.04, last_speed=0.3)
    let_go(m)


def top_at(m, point, but=(), margin=0.012):
    """How high the parts stand at a point of the table (metres), from where they are: the top of whatever box
    of whatever part is over that point, or within a margin of it (a finger's width, for where a finger has to
    come down). Parts are taken as standing upright; one that lies is counted by a disc around its middle.
    but: parts that do not count."""
    top = 0.0
    for name, (shapes, _) in P.PARTS.items():
        if name in but:
            continue
        pose = m.pose(name)
        if not upright(pose):
            if np.linalg.norm(np.asarray(point[:2]) - frame(pose, [0.0, 0.0, 0.04])[:2]) < 0.05:
                top = max(top, pose[0][2] + 0.02)
            continue
        rel = rotate(quat_inv(pose[1]), np.array([point[0], point[1], pose[0][2]]) - pose[0])
        for kind, size, centre, _, _ in shapes:
            half = (size[0] / 2, size[1] / 2) if kind == "box" else (size[0], size[0])
            if abs(rel[0] - centre[0]) < half[0] + margin and abs(rel[1] - centre[1]) < half[1] + margin:
                top = max(top, pose[0][2] + centre[2] + (size[2] if kind == "box" else size[1]) / 2)
    return top


def sweep(m, thing, middle=(0.0, 0.0, 0.04)):
    """Push a screw that lies where the gripper cannot get around it (its head on the wheel base, against the
    body) off to the open table with the closed fingers. Looks for a direction in which the fingers can come
    down behind it and there is room ahead. Also for the top wing (middle: its own middle). Returns None, or
    why not."""
    pose = m.pose(thing)
    mid = frame(pose, list(middle))
    away = mid[:2] - m.pose("wheel_base")[0][:2]
    best = None
    for k in range(12):
        angle = k * math.pi / 6
        d = np.array([math.cos(angle), math.sin(angle)])
        start, end = mid[:2] - 0.05 * d, mid[:2] + 0.11 * d
        # the fingertips at the screw's own height, just clear of what it lies on
        height = max(mid[2] - 0.004, top_at(m, mid, but=(thing,), margin=0.0) + 0.004, 0.010)
        if top_at(m, start, but=(thing,)) > height - 0.002:
            continue  # something stands where the fingers would have to come down
        if not (0.30 < end[0] < 0.70 and abs(end[1]) < 0.36) or top_at(m, end, but=(thing,)) > 0.004:
            continue  # it would be pushed off the reach of the arm, or against another part
        score = float(d @ away)  # as far from the airplane as can be
        if best is None or score > best[0]:
            best = (score, d, start, end, height)
    if best is None:
        return "no room to push the %s away" % thing.replace("_", " ")
    _, d, start, end, height = best
    yaw = easiest((math.atan2(d[1], d[0]) + math.pi / 2, math.atan2(d[1], d[0]) - math.pi / 2), start)  # the two fingers side by side, as a bar
    m.gripper(True, 0.6)
    here, _ = m.hand()
    if here[2] < TRAVEL - 0.03:
        m.move([here[0], here[1], TRAVEL], seconds=5, passing=True)
    m.move([start[0], start[1], TRAVEL], yaw, passing=True)
    m.move([start[0], start[1], height], yaw, seconds=6, within=0.004, speed=0.5)
    m.move([end[0], end[1], height], yaw, seconds=8, within=0.01, speed=0.3)
    m.move([end[0], end[1], TRAVEL], yaw, seconds=5, passing=True)
    m.gripper(False, 0.3)
    return None


def clear(m, thing):
    """A screw or the drill that lies on its side: taken across its middle and laid on a free spot of the table.
    It stays lying; this only gets it out of the way. A screw that the fingers cannot get around (it lies with
    its head on the wheel base or against the body) is pushed off to the open table instead."""
    if thing not in P.SCREWS + ("drill",):
        return "only for a screw or the drill"
    for attempt in range(2):  # it can slip out of the fingers on the way up, and then lies somewhere else
        pose = m.pose(thing)
        if upright(pose):
            return "it stands upright: use put_back"
        axis = rotate(pose[1], [0, 0, 1.0])
        at = frame(pose, [0.0, 0.0, 0.075 if thing != "drill" else 0.080])  # the head of a screw, the middle of the drill
        at[2] = max(at[2], 0.007)
        yaw = easiest((math.atan2(axis[1], axis[0]), math.atan2(axis[1], axis[0]) + math.pi), at)  # fingers across it
        m.gripper(False, 0.3)
        here, _ = m.hand()
        if here[2] < TRAVEL - 0.03:
            m.move([here[0], here[1], TRAVEL], seconds=5, passing=True)
        m.move([at[0], at[1], TRAVEL], yaw, passing=True)
        m.move([at[0], at[1], at[2] + 0.04], yaw, within=0.006)
        m.move(at, yaw, seconds=5, within=0.002, speed=0.35)
        if m.hand()[0][2] > at[2] + 0.012:
            # The fingers came down on something beside it and stopped short. Closing and pulling from here is
            # what shoved the wheel base 5 cm and tipped the body over (layout 5110). Up again, and push instead.
            m.move([at[0], at[1], TRAVEL], yaw, seconds=6, within=0.01)
            break
        m.gripper(True)
        if m.width() > (0.030 if thing != "drill" else 0.042):
            # Wider than a screw's head: the fingers have closed on something else as well (seen: the tip of the
            # wheel base's lower wing, and the airplane dragged 13 cm). Let go at once, and push instead.
            m.gripper(False, 0.4)
            m.move([at[0], at[1], TRAVEL], yaw, seconds=6, within=0.01)
            break
        m.move([at[0], at[1], TRAVEL], yaw, seconds=6, within=0.01)
        if m.held() == thing:
            put_down(m)
            return None
    m.gripper(False, 0.3)
    if thing in P.SCREWS:
        before = frame(m.pose(thing), [0.0, 0.0, 0.04])
        problem = sweep(m, thing)
        after = frame(m.pose(thing), [0.0, 0.0, 0.04])
        if problem is None and (np.linalg.norm(after[:2] - before[:2]) > 0.04 or after[2] < 0.012) and top_at(m, after, but=(thing,)) < 0.004:
            return None  # it lies on the open table now
        return "could not get the %s out of the way%s: it lies at x %.2f, y %.2f" % (
            thing.replace("_", " "), " (%s)" % problem if problem else "", after[0], after[1])
    return "could not take the %s: it slipped out of the gripper twice and now lies at x %.2f, y %.2f" % (
        thing.replace("_", " "), m.pose(thing)[0][0], m.pose(thing)[0][1])


def turn_about(axis, angle):
    """A turn by an angle about an axis, as a quaternion."""
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    return np.array([math.cos(angle / 2), *(axis * math.sin(angle / 2))])


def reach_ok(yaw, x, y):
    """Whether the wrist can turn the down-pointing hand this far at this place, with room to spare."""
    return abs(wrist(yaw, (x, y))) < 2.5


def stand_drill(m):
    """The drill, lying on its side, back upright in its stand. It is taken near its top with the hand pointing
    down, lifted, and the hand is tipped over until the drill hangs with its bit down; then it goes into the cup
    from the side. If the drill lies with its top toward the robot it is first turned on the table."""
    from plane_world import quat_mul

    for _ in range(3):
        pose = m.pose("drill")
        if upright(pose):
            return put_back(m, "drill")
        if abs(rotate(pose[1], [0, 0, 1.0])[2]) > 0.25:  # it leans on something: taken so, it would hang askew
            clear(m, "drill")
            pose = m.pose("drill")
            if upright(pose):
                return put_back(m, "drill")
        axis = rotate(pose[1], [0, 0, 1.0])
        lying = math.atan2(axis[1], axis[0])  # where its top points
        at = frame(pose, [0.0, 0.0, 0.105])
        at[2] = max(at[2], 0.012)
        stand = m.pose("drill_stand")
        out = math.atan2(stand[0][1], stand[0][0])  # away from the robot, at the stand
        # The arm reaches the stand with a level hand only when the hand points to the left of "away from the robot"
        # (measured: 45 to 180 degrees to the left work on both halves of the table, to the right none does).
        side = out + math.radians(65)
        m.gripper(False, 0.3)
        here, _ = m.hand()
        if here[2] < TRAVEL - 0.03:
            m.move([here[0], here[1], TRAVEL], seconds=5, passing=True)
        if not reach_ok(lying, at[0], at[1]):  # turn it on the table by a quarter, and look again
            g = wrap(lying + math.pi)
            m.move([at[0], at[1], TRAVEL], g, passing=True)
            m.move([at[0], at[1], at[2] + 0.04], g, within=0.006)
            m.move(at, g, seconds=6, within=0.002, speed=0.35)
            m.gripper(True)
            m.move([at[0], at[1], 0.10], g, seconds=4)
            m.move([at[0], at[1], 0.10], wrap(g + (math.pi / 2 if reach_ok(g + math.pi / 2, at[0], at[1]) else -math.pi / 2)), seconds=5)
            m.move([at[0], at[1], at[2] + 0.003], seconds=4, within=0.002, speed=0.3)
            let_go(m)
            continue
        m.move([at[0], at[1], TRAVEL], lying, passing=True)
        m.move([at[0], at[1], at[2] + 0.04], lying, within=0.006)
        m.move(at, lying, seconds=6, within=0.002, speed=0.35)
        m.gripper(True)
        m.move([at[0], at[1], TRAVEL], lying, seconds=6, within=0.01)
        # To a roomy spot further out, turning the hand so that its x points where the cup will be entered from.
        # The turn goes in parts through "straight ahead", never the short way round behind the wrist's limit.
        roomy = np.array([0.50 * math.cos(out), 0.50 * math.sin(out), 0.32])
        hand, _ = m.hand()
        a, b = wrap(lying - math.atan2(hand[1], hand[0])), wrap(side - out)
        for part in (0.34, 0.67, 1.0):
            spot = hand + part * (roomy - hand)
            m.move(spot, math.atan2(spot[1], spot[0]) + a + part * (b - a), seconds=6, within=0.02)
        m.move(roomy, side, seconds=5, within=0.01)
        fingers = rotate(down_quat(side), [0.0, 1.0, 0.0])  # the line between the fingers
        for part in (0.25, 0.5, 0.75, 1.0):  # tip the hand over, about that line, in four parts
            m.move(roomy, quat=quat_mul(turn_about(fingers, part * math.pi / 2), down_quat(side)), seconds=5, within=0.01)
        level = quat_mul(turn_about(fingers, math.pi / 2), down_quat(side))
        for height, speed, within in ((0.07, 1.0, 0.006), (0.0, 0.3, 0.002)):  # over the cup, then down into it
            hand, _ = m.hand()
            tip = m.pose("drill")[0]
            goal = frame(stand, [0.0, 0.0, P.STAND_TOP - P.DRILL_BIT + height]) + (hand - tip)
            if height:
                m.move([goal[0], goal[1], hand[2]], quat=level, seconds=6, within=0.006)
            m.move(goal, quat=level, seconds=6, within=within, speed=speed)
        m.gripper(False)
        hand, _ = m.hand()
        m.move(hand - 0.08 * np.array([math.cos(side), math.sin(side), 0.0]), quat=level, seconds=4, within=0.01)
        hand, _ = m.hand()
        m.move([hand[0], hand[1], TRAVEL], quat=level, seconds=5, within=0.02)
        for part in (0.5, 0.0):  # the hand back to pointing down
            m.move([hand[0], hand[1], TRAVEL], quat=quat_mul(turn_about(fingers, part * math.pi / 2), down_quat(side)), seconds=5, within=0.02)
        return None if upright(m.pose("drill")) else "it did not end upright"
    return "it could not be turned into reach"


def lay_wing_flat(m):
    """The top wing leaning on something (the policy drops it in front of the airplane's nose, one edge up on the
    wheel base): its knob is then tilted and cannot be taken. It is taken across its width instead, 60 mm, with
    the hand tilted as the wing is, lifted, levelled and laid flat on a free spot. Returns None, or why not."""
    from plane_world import DOWN

    pose = m.pose("top_wing")
    up = rotate(pose[1], [0, 0, 1.0])
    if up[2] < 0.5:
        return "the top wing stands on edge or lies upside down: no program here can take it"
    if wing_flat(m) is None:
        return None
    # Across its width, to one side of the knob: a place along it where both fingers can come down beside its
    # edges (nothing of another part there as high as the wing), the highest such place first.
    across = rotate(pose[1], [1.0, 0, 0])
    grips = []
    for y in (0.075, -0.075, 0.10, -0.10, 0.05, -0.05):
        # The fingertips a little below its underside, so that the pads lie against the whole of its two edges:
        # holding it by the upper third of its 12 mm, the pads squeezed it out like a wedge. That needs room
        # under it, which there is where it stands off the table.
        g = frame(pose, [0.0, y, -0.004])
        beside = max(top_at(m, g[:2] + s * 0.042 * across[:2], but=("top_wing",), margin=0.006) for s in (1, -1))
        if beside < g[2] - 0.002:
            grips.append(g)
    if not grips:  # the fingers cannot get beside it anywhere: pushed off whatever it lies on instead
        sweep(m, "top_wing", middle=(0.0, 0.0, 0.006))
        m.wait(0.5)
        return wing_flat(m)
    grip = max(grips, key=lambda g: g[2])
    tilted = quat_mul(pose[1], quat_mul(yaw_quat(-math.pi / 2), DOWN))  # the fingers along its width, the hand square to it
    spot = free_spot(m, ((0.45, 0.62), (-0.28, 0.28)))
    m.gripper(False, 0.3)
    here, _ = m.hand()
    if here[2] < TRAVEL - 0.03:
        m.move([here[0], here[1], TRAVEL], seconds=5, passing=True)
    above = grip + 0.08 * up
    m.move([above[0], above[1], TRAVEL], seconds=6, within=0.02, quat=tilted)
    m.move(above, seconds=6, within=0.01, quat=tilted)
    m.move(grip, seconds=6, within=0.003, speed=0.4, quat=tilted)
    m.gripper(True)
    if 0.045 < m.width() < 0.075:
        m.move([grip[0], grip[1], grip[2] + 0.12], seconds=6, within=0.01, quat=tilted)
        g = hand_yaw(m)
        m.move([grip[0], grip[1], grip[2] + 0.12], g, seconds=5, within=0.02)  # level
        m.move([spot[0], spot[1], 0.15], g, seconds=8, within=0.01)
        m.move([spot[0], spot[1], 0.011], g, seconds=8, within=0.003, speed=0.3)
        let_go(m)
    else:  # not between the fingers: away again, and see where that left it
        m.gripper(False, 0.3)
        m.move([grip[0], grip[1], TRAVEL], seconds=6, within=0.02, quat=tilted)
    m.wait(0.5)
    return wing_flat(m)


def wing_flat(m):
    """None if the top wing lies flat on the open table, where its knob can be taken; else what is the matter."""
    pose = m.pose("top_wing")
    if lean(pose) < 8 and pose[0][2] < 0.012:
        return None
    return "the top wing still does not lie flat on the table"


def take_off_wing(m):
    """The top wing from wherever it is to a free spot of the table, hole to the left as the robot sees it."""
    pose, body = m.pose("top_wing"), m.pose("body")
    on_body = np.linalg.norm(rotate(quat_inv(body[1]), pose[0] - body[0])[:2] - np.array(P.WING_ON_BODY[:2])) < 0.06
    if lean(pose) > 8 and not on_body:  # it leans on something beside the airplane: flat on the table first
        if lay_wing_flat(m):
            sweep(m, "top_wing", middle=(0.0, 0.0, 0.006))  # not taken by its edges: pushed off what it leans on
            m.wait(0.5)
            problem = wing_flat(m)
            if problem:
                return problem
    for attempt in range(2):
        spot = free_spot(m, ((0.50, 0.58), (-0.32, 0.32)))
        hold = pick(m, "top_wing", wrap(math.pi / 2 - yaw_of(m.pose("top_wing")[1])), spot)
        if m.held() == "top_wing":
            carry_to(m, hold, [spot[0], spot[1], 0.0], math.pi / 2, above=0.03)
            let_go(m)
            return None
        # It lies against something that keeps the fingers off its knob (seen: on the airplane's nose, in front of
        # it on the wheel base). Then by its two long edges to a free spot, and from there by the knob.
        m.gripper(False, 0.3)
        if attempt or lay_wing_flat(m):
            break
    return "the knob of the top wing could not be taken where it lies"


def right_body(m):
    """The body lying on its side: taken by the upper part of its two faces (it is 45 mm thick there), lifted,
    carried to a free spot, turned in the air until its underside looks nearly down, and let go just above the
    table, where it falls the last few degrees onto its underside. (Pushing it over was tried first: it slides.)
    Returns None, or why not."""
    for attempt in range(2):
        pose = m.pose("body")
        if lean(pose) < 30:
            return None
        up = rotate(pose[1], [0, 0, 1.0])  # the way its upper face looks: level with the table when it lies on its side
        if np.linalg.norm(up[:2]) < 0.7:
            return "the body lies upside down or leans on something: no program here can right it"
        h = up[:2] / np.linalg.norm(up[:2])
        along = rotate(pose[1], [1.0, 0, 0])
        along[2] = 0.0
        along /= np.linalg.norm(along)
        grip = frame(pose, [0.03, 0.0, P.BODY_TOP / 2])  # between the two ridges, in the middle of its thickness
        grip[2] = 0.038  # 12 mm below the edge that is up
        # the fingers on its two faces: the hand's turn is the way the line across the fingers looks, here along the body
        g = easiest((math.atan2(along[1], along[0]), math.atan2(along[1], along[0]) + math.pi), grip)
        # the turn about its long axis that brings the underside (it looks toward -h) to look down
        sign = 1.0 if rotate(turn_about(along, math.pi / 2), [-h[0], -h[1], 0.0])[2] < 0 else -1.0
        spot = free_spot(m, ((0.45, 0.62), (-0.28, 0.28)))
        m.gripper(False, 0.3)
        here, _ = m.hand()
        if here[2] < TRAVEL - 0.03:
            m.move([here[0], here[1], TRAVEL], seconds=5, passing=True)
        m.move([grip[0], grip[1], TRAVEL], g, passing=True)
        m.move(grip, g, seconds=6, within=0.003, speed=0.5)
        m.gripper(True)
        if m.width() < 0.030:
            m.gripper(False, 0.3)
            m.move([grip[0], grip[1], TRAVEL], g, seconds=5, passing=True)
            continue  # the fingers closed on less than its thickness: not on its two faces
        m.move([grip[0], grip[1], 0.20], g, seconds=6, within=0.01)
        m.move([spot[0], spot[1], 0.20], g, seconds=8, within=0.01)
        # Turned by 50 degrees: past the 42 at which it tips onto its underside by itself, and as far as the hand
        # can go without its housing meeting the table when the body's lowest edge is just above it.
        for angle in (25, 50):
            m.move([spot[0], spot[1], 0.20], seconds=5, within=0.015,
                   quat=quat_mul(turn_about(along, sign * math.radians(angle)), down_quat(g)))
        tilted = quat_mul(turn_about(along, sign * math.radians(50)), down_quat(g))
        m.move([spot[0], spot[1], 0.047], seconds=8, within=0.004, speed=0.3, quat=tilted)  # its lowest edge 5 mm up
        m.gripper(False, 0.5)
        m.wait(0.3)
        back = rotate(tilted, [0.0, 0.0, 1.0]) if rotate(tilted, [0.0, 0.0, 1.0])[2] > 0 else -rotate(tilted, [0.0, 0.0, 1.0])
        out = np.array([spot[0], spot[1], 0.047]) + 0.08 * back  # the fingers straight back out, the way they point
        m.move(out, seconds=5, within=0.01, speed=0.4, quat=tilted)
        m.wait(0.5)
        m.move([out[0], out[1], TRAVEL], g, seconds=6, passing=True)
    return None if lean(m.pose("body")) < 30 else "the body still lies on its side"


def to_table(m, name):
    """The body or the top wing from wherever it sits askew (on the airplane, on another part) to a free spot of
    the table, where it lies flat and can be taken properly."""
    if name == "top_wing":
        return take_off_wing(m)
    if lean(m.pose(name)) > 45:
        problem = right_body(m)
        if problem:
            return problem
        if not (lean(m.pose(name)) > 4 or m.pose(name)[0][2] > 0.012):
            return None  # it lies flat on the table now, ready to be taken
    spot = free_spot(m, ((0.50, 0.60), (-0.32, 0.32)))
    hold = pick(m, name)
    carry_to(m, hold, [spot[0], spot[1], 0.0], hold[1] + hand_yaw(m), above=0.03)
    let_go(m)
    m.wait(0.5)
    # Taken while it leaned on something, it can roll out of the fingers on the way and land on its side. Put into
    # the tray like that it jams there (seen twice), so say so instead.
    if lean(m.pose(name)) > 45:
        return right_body(m)


def tug_wing(m):
    """Pull the top wing up two centimetres and see whether the airplane comes along."""
    point, angle = P.GRASP["top_wing"]
    pose = m.pose("top_wing")
    at = frame(pose, point)
    g = easiest((yaw_of(pose[1]) + math.radians(angle), yaw_of(pose[1]) + math.radians(angle) + math.pi), at)
    parts = ("top_wing", "body", "wheel_base") + tuple(P.SCREWS)
    before = {n: m.pose(n)[0][2] for n in parts}
    m.gripper(False, 0.3)
    here, _ = m.hand()
    if here[2] < TRAVEL - 0.03:
        m.move([here[0], here[1], TRAVEL], seconds=5)
    m.move([at[0], at[1], TRAVEL], g)
    m.move([at[0], at[1], at[2] + 0.04], g)
    m.move(at, g, seconds=5, within=0.002, speed=0.35)
    m.gripper(True)
    # Full pull: asked for a fifth of it, the arm does not lift the airplane at all (a small step ahead of where
    # the hand is makes a small force, and the assembled airplane weighs half a kilogram).
    # Read on the way up as well as at the top: the knob is small, and an airplane that came up in one piece can
    # slip out of the fingers before the hand has stopped (seen once: up 13 mm, then down again, and "0 g").
    rise = {n: 0 for n in parts}
    for lift in (0.007, 0.014, 0.02, None):
        if lift is None:
            m.wait(0.5)
        else:
            m.move([at[0], at[1], at[2] + lift], g, seconds=2, within=0.002)
        now = {n: round(1000 * (m.pose(n)[0][2] - z)) for n, z in before.items()}
        if now["top_wing"] >= rise["top_wing"]:
            rise = now  # what was up with the wing when the wing was highest
    m.move(at, g, seconds=4, within=0.002, speed=0.2)
    let_go(m)
    # The arm lifts the assembled airplane by only a few millimetres; what counts is what came along with the wing.
    came = [n for n in ("body", "wheel_base") if rise[n] >= 2 and rise[n] >= 0.6 * rise["top_wing"]]
    if rise["top_wing"] < 2:
        verdict = "could not pull: the wing did not come up (the knob was not in the gripper, or something holds the airplane down)"
    elif len(came) == 2:
        verdict = "the whole airplane came up with the wing: it holds"
    else:
        verdict = "NOT held together: came up with the wing: %s" % (came or "nothing")
    # What the hand had to carry, as an arm that weighs its load would feel it (to 10 g): the wing and all that rose with it.
    lifted = sum(P.PARTS[n][1] for n in parts if rise[n] >= 2 and rise[n] >= 0.6 * rise["top_wing"]) if rise["top_wing"] >= 2 else 0.0
    return dict(verdict=verdict, rise_mm={n: rise[n] for n in ("top_wing", "body", "wheel_base")}, lifted_g=int(round(lifted * 100) * 10))


PROGRAMS = {
    "body": put_body, "wing": put_wing,
    "tail_screw": lambda m: put_screw(m, "tail"), "wing_screw": lambda m: put_screw(m, "wing"),
    "tail_tight": lambda m: tighten(m, "tail"), "wing_tight": lambda m: tighten(m, "wing"),
    "tail_drill": drill_back, "wing_drill": drill_back,
}
REPAIRS = {"approach": approach, "put_down": lambda m, thing="": put_down(m), "put_back": put_back, "clear": clear,
           "right_body": lambda m, thing="": right_body(m), "lay_wing_flat": lambda m, thing="": lay_wing_flat(m),
           "stand_drill": lambda m, thing="": stand_drill(m),
           "take_off_wing": lambda m, thing="": take_off_wing(m), "tug_wing": lambda m, thing="": tug_wing(m)}


def in_the_way(m, key):
    """Screws that are where this step needs room: one that lies or stands on the airplane without being down in a
    hole (its foot or its head over the body), and, before the top wing goes on, one in the wing hole. A tightened
    screw cannot be moved and is not listed."""
    body, base, out = m.pose("body"), m.pose("wheel_base"), []
    for s in P.SCREWS:
        hole, pose = m.hole(s), m.pose(s)
        if hole:
            if key == "wing" and hole == "wing" and not m.tight("wing"):
                out.append(s)
            continue
        for end in (0.0, P.SCREW_HEAD_TOP):
            rel = rotate(quat_inv(body[1]), frame(pose, [0.0, 0.0, end]) - body[0])
            if -0.11 < rel[0] < 0.09 and abs(rel[1]) < 0.04 and rel[2] > P.BODY_TOP - 0.02:
                out.append(s)
                break
            # Before the body goes on: a screw in the wheel base's tray, where the body has to sit. (Seen: a screw
            # that fell into the tray, and the body put down on top of it.)
            on_base = rotate(quat_inv(base[1]), frame(pose, [0.0, 0.0, end]) - base[0])
            if key == "body" and -0.115 < on_base[0] < 0.095 and abs(on_base[1]) < 0.04 and on_base[2] > 0.02:
                out.append(s)
                break
    return out


def make_ready(m, key):
    """Everything that has to be set right before a step can be done in the ordinary way, from wherever a policy
    left things. Returns (the part the hand holds and can go on with, or None; what cannot be set right, or None).
    What the hand holds is kept if it is this step's part and put away if it is not; a part that is already in
    place is let go of; an askew body or wing is laid flat on the table; screws in the way are removed; a fallen
    drill is stood up."""
    hole = key.split("_")[0]
    want = {"body": ("body",), "wing": ("top_wing",)}.get(key) or (P.SCREWS if key.endswith("_screw") else ("drill",))
    held = m.held()
    if held and m.placed(held):  # stopped just before letting go of a part that is already where it belongs
        let_go(m, 0.08)
        held = None
    near = held in want and m.near_seat(held)
    if near and (held not in P.SCREWS or near == hole):  # it rests on the rim of its place: do_step lets go of it
        return held, None
    if held in ("body", "top_wing") and lean(m.pose(held)) > 5:  # it hangs askew in the hand: it would not go on
        put_down(m)
        held = None
    if held in ("body", "top_wing"):  # these go on in one way only: can the wrist turn that far over there?
        onto = m.pose("wheel_base" if held == "body" else "body")
        if held not in want or not reach_ok(wrap(yaw_of(onto[1]) - in_hand(m, held)[1]), onto[0][0], onto[0][1]):
            put_down(m)
            held = None
    elif held and (held not in want or not upright(m.pose(held))):
        (put_back if upright(m.pose(held)) else put_down)(m, *((held,) if upright(m.pose(held)) else ()))
        held = None
    for screw in in_the_way(m, key):  # a screw in the wrong hole, or lying on the airplane
        if screw != held:
            (put_back if upright(m.pose(screw)) else clear)(m, screw)
    part = {"body": "body", "wing": "top_wing"}.get(key)
    if part and not held and not m.placed(part) and (lean(m.pose(part)) > 4 or m.pose(part)[0][2] > 0.012):
        problem = to_table(m, part)  # it sits askew on something: taken from there it would hang askew in the hand
        if problem:
            return None, problem
    if key.endswith(("_tight", "_drill")) and not held and not upright(m.pose("drill")):
        problem = stand_drill(m)
        if problem and not upright(m.pose("drill")):  # once more from a free spot of the table
            clear(m, "drill")
            problem = stand_drill(m)
        if problem:
            return None, problem
    return held, None


def do_step(m, key, held=None):
    """The step in the ordinary way: with the part that is already in the hand, or from taking it."""
    hole = key.split("_")[0]
    # The hand holds this step's part on the rim of its seat, hole or stand, near enough for it to slide in by
    # itself: the step is to let go. (A policy that never saw this kept pressing the part down on the rim.)
    near = held and m.near_seat(held)
    if near and (held in ("body", "top_wing") or (held == "drill" and key.endswith("_drill")) or near == hole):
        return let_go(m, 0.08)
    if held in ("body", "top_wing"):
        return (place_body if held == "body" else place_wing)(m, in_hand(m, held))
    if key.endswith("_drill"):
        return drill_back(m)
    if key.endswith("_tight"):
        if m.tight(hole):
            return None
        return press_screw(m, in_hand(m, held), hole) if held == "drill" else PROGRAMS[key](m)
    if held:
        return place_screw(m, in_hand(m, held), hole)
    return PROGRAMS[key](m)


def finish(m, key):
    """A step from wherever things stand, for taking over from a policy that got stuck: first whatever has to be
    set right (make_ready), then the step itself (do_step)."""
    held, problem = make_ready(m, key)
    return problem or do_step(m, key, held)


def stage_done(world, key):
    """Whether a stage's goal holds, from the simulator's own state."""
    if key == "body":
        return world.body_seated()
    if key == "wing":
        return world.wing_seated()
    hole = key.split("_")[0]
    if key.endswith("_screw"):
        return any(world.hole_state(s)[0] == hole for s in P.SCREWS)
    if key.endswith("_tight"):
        return world.tight(hole)
    return world.tight(hole) and world.drill_home() and world.held() != "drill"  # the drill is back
