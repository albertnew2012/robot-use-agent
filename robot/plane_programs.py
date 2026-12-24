"""Programs that assemble the toy airplane with moves of the hand: the CaP side of the pipeline.

They serve twice: an agent calls them to repair what the policy got wrong, and run one after the other they are
the demonstrations the policy learns from. A program only talks to a mover, which knows how to move the hand,
work the gripper and say where a part is. DirectMover steps the simulator itself; the robot server has its own.
"""
import math

import numpy as np

import plane_parts as P
from plane_world import down_quat, quat_inv, rotate, yaw_of, yaw_quat

TRAVEL = 0.30  # height of the fingertip point when carrying something across the table
STAGES = [  # (key, what the policy is told, program)
    ("body", "put the airplane body on the wheel base"),
    ("tail_screw", "put a screw in the tail hole"),
    ("tail_tight", "tighten the tail screw with the drill"),
    ("wing", "put the top wing on the airplane body"),
    ("wing_screw", "put a screw in the wing hole"),
    ("wing_tight", "tighten the wing screw with the drill"),
]


WHOLE = "assemble the toy airplane"  # the one sentence for all six stages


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

    def move(self, target, yaw=None, seconds=10.0, within=0.004, speed=1.0, passing=False):
        """passing: a point on the way, where it is enough to come near without settling."""
        w = self.world
        within, turned = (0.02, 0.2) if passing else (within, 0.03)
        self.yaw = self.yaw if yaw is None else yaw
        quat, best, since = down_quat(self.yaw), 9.0, 0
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

    def move(self, target, yaw=None, seconds=10.0, within=0.004, speed=1.0, passing=False):
        self.yaw = self.yaw if yaw is None else yaw
        within, turned = (0.02, 0.2) if passing else (within, 0.03)
        report = self.robot._primitive("move", seconds, target=[float(v) for v in target], quat=down_quat(self.yaw).tolist(),
                                       within=within, turned=turned, speed=speed)
        return report["motion"]["reason"]

    def gripper(self, closed, seconds=0.6):
        self.robot._primitive("gripper", seconds, grip=1.0 if closed else -1.0)

    def wait(self, seconds):
        self.robot._primitive("gripper", seconds, grip=self.robot.grip)


def upright(pose):
    return rotate(pose[1], [0, 0, 1.0])[2] > 0.9


def frame(pose, offset):
    """A point given in a part's frame, in the world."""
    return pose[0] + rotate(pose[1], offset)


def pick(m, name, turn=0.0):
    """Take hold of a part from above, where it is made to be held. Returns how it then sits in the hand.
    turn: how far the part will be turned about the vertical before it is put down. Either finger may be on either
    side, and of the two ways to take hold the one is chosen that keeps the wrist away from its limits."""
    point, angle = P.GRASP[name]
    pose = m.pose(name)
    at = frame(pose, point)
    yaw = wrap(yaw_of(pose[1]) + math.radians(angle))
    yaw = min((yaw, wrap(yaw + math.pi)), key=lambda g: max(abs(g), abs(g + turn)))
    m.gripper(False, 0.3)
    here, _ = m.hand()
    if here[2] < TRAVEL - 0.03:
        m.move([here[0], here[1], TRAVEL], seconds=5, passing=True)
    m.move([at[0], at[1], TRAVEL], yaw, passing=True)
    m.move([at[0], at[1], at[2] + 0.04], yaw, within=0.006)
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
    m.move([tip[0], tip[1], TRAVEL], g, passing=True)
    m.move([tip[0], tip[1], tip[2] + above + 0.03], g, passing=True)
    m.move([tip[0], tip[1], tip[2] + above], g, within=0.002, speed=0.5)
    return m.move([tip[0], tip[1], tip[2] - push], g, seconds=4, within=0.0015, speed=last_speed), tip, g


def let_go(m, up=0.10):
    m.gripper(False)
    here, _ = m.hand()
    m.move([here[0], here[1], min(here[2] + up, TRAVEL)], seconds=4)


def put_body(m):
    base = m.pose("wheel_base")
    hold = pick(m, "body", wrap(yaw_of(base[1]) - yaw_of(m.pose("body")[1])))
    carry_to(m, hold, frame(base, P.BODY_ON_BASE), yaw_of(base[1]))
    let_go(m)


def put_wing(m):
    body = m.pose("body")
    hold = pick(m, "top_wing", wrap(yaw_of(body[1]) - yaw_of(m.pose("top_wing")[1])))
    carry_to(m, hold, frame(body, P.WING_ON_BODY), yaw_of(body[1]))
    let_go(m)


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


def nearest_turn(now, wanted, period):
    """The turn nearest to the present one among those that look the same as the wanted one."""
    return now + wrap(wanted - now, period)


def put_screw(m, hole):
    screw = free_screw(m)
    if screw is None:
        return "no screw stands upright outside the airplane"
    hold = pick(m, screw)
    top, yaw = hole_top(m, hole)
    # The fingers come down on the body's two sides: along the body they would meet the tail fin or the wing's knob.
    turn = hold[1] + nearest_turn(m.yaw, yaw, math.pi)
    carry_to(m, hold, top - np.array([0.0, 0.0, P.SCREW_SHAFT]), turn, above=0.075, last_speed=0.3)
    let_go(m, 0.08)


def tighten(m, hole):
    hold = pick(m, "drill")
    top, _ = hole_top(m, hole)
    head = top + np.array([0.0, 0.0, P.SCREW_SINK + 0.010])  # the head's top while the screw is not yet down
    _, tip, g = carry_to(m, hold, head, hold[1] + m.yaw, above=0.02, last_speed=0.2, push=0.003)
    m.wait(1.1)
    m.move([tip[0], tip[1], tip[2] - P.SCREW_SINK - 0.003], g, seconds=2.5, within=0.0015, speed=0.2)
    m.move([tip[0], tip[1], TRAVEL], g, seconds=5)
    hold = in_hand(m, "drill")  # pressing may have shifted it between the fingers
    stand = m.pose("drill_stand")
    turn = nearest_turn(hold[1] + m.yaw, yaw_of(stand[1]), math.pi / 2)
    carry_to(m, hold, frame(stand, [0.0, 0.0, P.STAND_TOP - P.DRILL_BIT]), turn, above=0.04, last_speed=0.3)
    let_go(m)


def approach(m, name):
    """The open gripper above a part, turned as for taking it, or above a hole."""
    if name in ("tail_hole", "wing_hole"):
        at, g = hole_top(m, name[:-5])[0], m.yaw
    else:
        point, angle = P.GRASP[name]
        pose = m.pose(name)
        at, g = (frame(pose, point), wrap(yaw_of(pose[1]) + math.radians(angle), math.pi)) if upright(pose) else (pose[0], m.yaw)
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
    turn = hold[1] + nearest_turn(m.yaw, yaw_of(home[1]), math.pi) if thing != "drill" else \
        nearest_turn(hold[1] + m.yaw, yaw_of(home[1]), math.pi / 2)
    carry_to(m, hold, at, turn, above=0.075 if thing != "drill" else 0.04, last_speed=0.3)
    let_go(m)


def clear(m, thing):
    """A screw or the drill that lies on its side: taken across its middle and laid on a free spot of the table.
    It stays lying; this only gets it out of the way."""
    if thing not in P.SCREWS + ("drill",):
        return "only for a screw or the drill"
    pose = m.pose(thing)
    if upright(pose):
        return "it stands upright: use put_back"
    axis = rotate(pose[1], [0, 0, 1.0])
    at = frame(pose, [0.0, 0.0, 0.075 if thing != "drill" else 0.080])  # the head of a screw, the middle of the drill
    at[2] = max(at[2], 0.007)
    yaw = wrap(math.atan2(axis[1], axis[0]), math.pi)  # fingers across it
    m.gripper(False, 0.3)
    here, _ = m.hand()
    if here[2] < TRAVEL - 0.03:
        m.move([here[0], here[1], TRAVEL], seconds=5, passing=True)
    m.move([at[0], at[1], TRAVEL], yaw, passing=True)
    m.move([at[0], at[1], at[2] + 0.04], yaw, within=0.006)
    m.move(at, yaw, seconds=5, within=0.002, speed=0.35)
    m.gripper(True)
    m.move([at[0], at[1], TRAVEL], yaw, seconds=6, within=0.01)
    put_down(m)


def take_off_wing(m):
    """The top wing from wherever it is to a free spot of the table, hole to the left as the robot sees it."""
    spot = free_spot(m, ((0.50, 0.58), (-0.32, 0.32)))
    hold = pick(m, "top_wing", wrap(math.pi / 2 - yaw_of(m.pose("top_wing")[1])))
    carry_to(m, hold, [spot[0], spot[1], 0.0], math.pi / 2, above=0.03)
    let_go(m)


def tug_wing(m):
    """Pull the top wing up two centimetres and see whether the airplane comes along."""
    point, angle = P.GRASP["top_wing"]
    pose = m.pose("top_wing")
    at, g = frame(pose, point), wrap(yaw_of(pose[1]) + math.radians(angle), math.pi)
    before = {n: m.pose(n)[0][2] for n in ("top_wing", "body", "wheel_base")}
    m.gripper(False, 0.3)
    here, _ = m.hand()
    if here[2] < TRAVEL - 0.03:
        m.move([here[0], here[1], TRAVEL], seconds=5)
    m.move([at[0], at[1], TRAVEL], g)
    m.move([at[0], at[1], at[2] + 0.04], g)
    m.move(at, g, seconds=5, within=0.002, speed=0.35)
    m.gripper(True)
    m.move([at[0], at[1], at[2] + 0.02], g, seconds=4, within=0.002, speed=0.2)
    m.wait(0.5)
    rise = {n: round(1000 * (m.pose(n)[0][2] - z)) for n, z in before.items()}
    m.move(at, g, seconds=4, within=0.002, speed=0.2)
    let_go(m)
    came = [n for n in ("body", "wheel_base") if rise[n] >= 12]
    verdict = "the whole airplane came up with the wing: it holds" if len(came) == 2 and rise["top_wing"] >= 12 else \
        "NOT held together: came up with the wing: %s" % (came or "nothing")
    return dict(verdict=verdict, rise_mm=rise)


PROGRAMS = {
    "body": put_body, "wing": put_wing,
    "tail_screw": lambda m: put_screw(m, "tail"), "wing_screw": lambda m: put_screw(m, "wing"),
    "tail_tight": lambda m: tighten(m, "tail"), "wing_tight": lambda m: tighten(m, "wing"),
}
REPAIRS = {"approach": approach, "put_down": lambda m, thing="": put_down(m), "put_back": put_back, "clear": clear,
           "take_off_wing": lambda m, thing="": take_off_wing(m), "tug_wing": lambda m, thing="": tug_wing(m)}


def stage_done(world, key):
    """Whether a stage's goal holds, from the simulator's own state."""
    if key == "body":
        return world.body_seated()
    if key == "wing":
        return world.wing_seated()
    if key.endswith("_screw"):
        hole = key[:-6]
        return any(world.hole_state(s)[0] == hole for s in P.SCREWS)
    hole = key[:-6]
    drill = world.describe()["objects"]["drill"]["where"]
    return world.tight(hole) and drill == "in the drill stand"
