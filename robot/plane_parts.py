"""The toy airplane, as boxes and capsules. No simulator here: only shapes, masses and where things fit.

Every part has its own frame: x to the nose, y to the left, z up, origin at the middle of its underside.
A shape is (kind, size, centre, colour, collides):
    box      size = (x, y, z)
    capsule  size = (radius, whole length), upright
    disc     size = (radius, height), upright, for looks only

How it goes together (all screws are alike, and both go in from above):
    wheel base on the table  <-  body in its tray  <-  screw in the tail hole, tightened with the drill
                                 body  <-  top wing between the two ridges, hole toward the nose (knob toward the tail)
                                       <-  screw in the wing hole, tightened with the drill
"""
RED, BLUE, WHITE = (0.80, 0.07, 0.09), (0.08, 0.38, 0.80), (0.93, 0.93, 0.93)
GREY, TEAL, DARK, ORANGE = (0.50, 0.52, 0.55), (0.0, 0.55, 0.55), (0.08, 0.08, 0.09), (0.95, 0.50, 0.05)
WOOD = (0.72, 0.58, 0.40)


def plate(x0, x1, half_y, z0, z1, holes, side, colour):
    """A plate with square holes of the given side on its centre line, built from boxes around the holes."""
    h, zc, dz = side / 2, (z0 + z1) / 2, z1 - z0
    out = [("box", (x1 - x0, half_y - h, dz), ((x0 + x1) / 2, s * (half_y + h) / 2, zc), colour, True) for s in (1, -1)]
    edges = [x0] + [e for x in sorted(holes) for e in (x - h, x + h)] + [x1]
    for a, b in zip(edges[::2], edges[1::2]):
        out.append(("box", (b - a, side, dz), ((a + b) / 2, 0.0, zc), colour, True))
    return out


# Where things sit when assembled.
BODY_ON_BASE = (0.0, 0.0, 0.032)  # body frame in the wheel-base frame
WING_ON_BODY = (0.028, 0.0, 0.045)  # top-wing frame in the body frame
HOLES = {"tail": (-0.060, 0.0), "wing": (0.040, 0.0)}  # in the body frame; the wing hole takes the top wing with it
BODY_TOP, WING_THICK = 0.045, 0.012
KNOB = (-0.014, 0.0, 0.022)  # the top wing's knob: where it is along the chord, and its height
SCREW_SHAFT, SCREW_SINK = 0.060, 0.010  # shaft under the collar; how far tightening takes it down
SCREW_HEAD_TOP = 0.080
DRILL_BIT, DRILL_TOP = 0.030, 0.130
RACK_TOP, STAND_TOP = 0.065, 0.035
RACK_HOLES = (-0.045, -0.015, 0.015, 0.045)  # along the rack's x
SCREWS = ("screw_1", "screw_2", "screw_3", "screw_4")  # two are needed; two are spare, for when one is dropped

BASE = (
    plate(-0.110, 0.090, 0.035, 0.020, 0.032, [HOLES["tail"][0], HOLES["wing"][0]], 0.020, RED)  # keel
    + [("box", (0.060, 0.095, 0.012), (0.028, s * 0.0825, 0.026), RED, True) for s in (1, -1)]  # lower wing
    + [("box", (0.200, 0.006, 0.008), (-0.010, s * 0.032, 0.036), RED, True) for s in (1, -1)]  # tray, sides
    + [("box", (0.006, 0.070, 0.008), (x, 0.0, 0.036), RED, True) for x in (-0.107, 0.087)]  # tray, ends
    + [("box", (0.030, 0.014, 0.020), (0.028, s * 0.100, 0.010), DARK, True) for s in (1, -1)]  # wheels
    + [("box", (0.012, 0.012, 0.020), (-0.098, 0.0, 0.010), DARK, True)]  # tail skid
)
BODY = (
    plate(-0.100, 0.080, 0.025, 0.0, BODY_TOP, [HOLES["tail"][0], HOLES["wing"][0]], 0.013, BLUE)
    + [("box", (0.008, 0.050, 0.008), (x, 0.0, 0.049), WHITE, True) for x in (-0.010, 0.066)]  # ridges for the wing
    + [("box", (0.022, 0.008, 0.030), (-0.089, 0.0, 0.060), WHITE, True)]  # tail fin
    + [("box", (0.004, 0.070, 0.012), (0.083, 0.0, 0.026), ORANGE, False)]  # propeller
)
WING = (
    plate(-0.030, 0.030, 0.130, 0.0, WING_THICK, [0.012], 0.014, RED)
    # The knob is what the gripper takes the wing by, and it shows which way round the wing is: knob toward the tail.
    + [("box", (0.020, 0.018, KNOB[2]), (KNOB[0], 0.0, WING_THICK + KNOB[2] / 2), WHITE, True)]
    + [("box", (0.060, 0.012, 0.0006), (0.0, s * 0.118, WING_THICK), WHITE, False) for s in (1, -1)]
)
SCREW = [
    ("capsule", (0.004, SCREW_SHAFT), (0.0, 0.0, SCREW_SHAFT / 2), GREY, True),
    ("box", (0.016, 0.016, SCREW_SINK), (0.0, 0.0, SCREW_SHAFT + SCREW_SINK / 2), GREY, True),  # collar: index 1
    ("box", (0.018, 0.018, 0.010), (0.0, 0.0, SCREW_SHAFT + SCREW_SINK + 0.005), GREY, True),  # head
]
SCREW_COLLAR = 1
DRILL = [
    ("box", (0.007, 0.007, DRILL_BIT), (0.0, 0.0, DRILL_BIT / 2), DARK, True),
    ("box", (0.030, 0.030, 0.100), (0.0, 0.0, DRILL_BIT + 0.050), TEAL, True),
    ("box", (0.031, 0.031, 0.012), (0.0, 0.0, DRILL_BIT + 0.006), ORANGE, False),
]
RACK = plate(-0.065, 0.065, 0.022, 0.0, RACK_TOP, list(RACK_HOLES), 0.014, WOOD)
STAND = (  # a block with a hole for the bit, and a rim around the foot of the drill so that it cannot fall over.
    # The cup is wide enough for the drill's square foot at any turn.
    plate(-0.032, 0.032, 0.032, 0.0, STAND_TOP, [0.0], 0.016, WOOD)
    + [("box", (0.064, 0.009, 0.025), (0.0, s * 0.0275, STAND_TOP + 0.0125), WOOD, True) for s in (1, -1)]
    + [("box", (0.009, 0.046, 0.025), (s * 0.0275, 0.0, STAND_TOP + 0.0125), WOOD, True) for s in (1, -1)]
)

PARTS = {  # name: (shapes, mass in kg)
    "wheel_base": (BASE, 0.25), "body": (BODY, 0.20), "top_wing": (WING, 0.08),
    "drill": (DRILL, 0.15), "screw_rack": (RACK, 1.5), "drill_stand": (STAND, 1.2),
}
PARTS.update({name: (SCREW, 0.02) for name in SCREWS})
# Where the open gripper takes hold of a part from above: a point in the part's frame, and the angle of the line
# between the fingers against the part's y axis. Every part is held near its middle: held off-centre, a part
# that is pushed by the first finger turns instead of sliding, and is squeezed out.
GRASP = {
    "body": ((-0.010, 0.0, 0.026), 0.0),
    "top_wing": ((KNOB[0], 0.0, WING_THICK + 0.012), 0.0),
    "drill": ((0.0, 0.0, 0.095), 0.0),
}
GRASP.update({name: ((0.0, 0.0, 0.0755), 0.0) for name in SCREWS})
