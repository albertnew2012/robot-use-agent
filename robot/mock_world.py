"""A toy tabletop plus a scripted stand-in for the VLA. No GPU, no physics engine.

The stand-in policy has the flaws that make supervision worth having: it reads object
positions once, never checks whether a grasp held, and never says it is done.
"""
import numpy as np
from PIL import Image, ImageDraw

COLORS = {"red block": (210, 50, 50), "blue block": (50, 90, 210), "green block": (40, 160, 80)}
TRAYS = {"left tray": (-0.20, 0.10), "right tray": (0.20, 0.10)}
HOVER, GRASP_Z, HOLD_WIDTH, OPEN_WIDTH = 0.15, 0.02, 0.03, 0.08


class MockWorld:
    task = "Put the red block in the left tray and the blue block in the right tray."
    pos_scale = 0.005  # metres moved per step by an action of 1.0
    rot_scale = 1.0
    start_position = [0.0, 0.0, HOVER]
    hz = 20
    empty_width = 0.005  # closed gripper narrower than this holds nothing
    low, high = np.array([-0.3, -0.3, 0.01]), np.array([0.3, 0.3, 0.3])

    def __init__(self, seed=0, slips=1):
        rng = np.random.default_rng(seed)
        self.objects = {}
        for name, x in zip(COLORS, (-0.12, 0.0, 0.12)):
            self.objects[name] = np.array([x + rng.uniform(-0.02, 0.02), -0.12 + rng.uniform(-0.03, 0.03), GRASP_Z])
        self.eef = np.array([0.0, 0.0, HOVER])
        self.closed, self.held = False, None
        self.slips_left, self.carried = slips, 0

    def step(self, action):
        self.eef = np.clip(self.eef + np.clip(action[:3], -1, 1) * self.pos_scale, self.low, self.high)
        want_closed = action[6] > 0
        if want_closed and not self.closed:
            near = [n for n, p in self.objects.items() if np.linalg.norm(p - self.eef) < 0.03]
            self.held = near[0] if near else None
            self.carried = 0
        if not want_closed and self.held:
            self.objects[self.held][2] = GRASP_Z
            self.held = None
        self.closed = want_closed
        if self.held:
            self.objects[self.held] = self.eef.copy()
            if np.linalg.norm(action[:2]) > 0.5:
                self.carried += 1
                if self.slips_left and self.carried > 15:  # the object slips out mid-carry
                    self.objects[self.held][2] = GRASP_Z
                    self.held, self.slips_left = None, self.slips_left - 1

    def observe(self):
        width = OPEN_WIDTH if not self.closed else (HOLD_WIDTH if self.held else 0.0)
        return {"eef_position": [round(float(v), 3) for v in self.eef], "gripper_width": width}

    def render(self):
        def px(x, y):
            return (int((x + 0.3) * 800), int((0.3 - y) * 800))

        top = Image.new("RGB", (480, 480), (225, 215, 195))
        side = Image.new("RGB", (480, 260), (235, 235, 235))
        d, s = ImageDraw.Draw(top), ImageDraw.Draw(side)
        for name, (x, y) in TRAYS.items():
            u, v = px(x, y)
            d.rectangle([u - 48, v - 48, u + 48, v + 48], outline=(90, 90, 90), width=4)
            d.text((u - 24, v + 52), name, fill=(60, 60, 60))
        s.line([0, 240, 480, 240], fill=(120, 100, 80), width=3)
        for name, p in sorted(self.objects.items(), key=lambda kv: kv[1][2]):
            u, v = px(p[0], p[1])
            d.rectangle([u - 14, v - 14, u + 14, v + 14], fill=COLORS[name])
            h = 240 - int(p[2] * 700)
            s.rectangle([u - 12, h - 12, u + 12, h + 12], fill=COLORS[name])
        u, v = px(self.eef[0], self.eef[1])
        d.ellipse([u - 20, v - 20, u + 20, v + 20], outline=(20, 20, 20), width=3)
        h = 240 - int(self.eef[2] * 700)
        gap = 8 if self.closed and not self.held else (15 if self.closed else 24)
        for dx in (-gap, gap):
            s.line([u + dx, h - 30, u + dx, h + 8], fill=(20, 20, 20), width=4)
        s.line([u - gap, h - 30, u + gap, h - 30], fill=(20, 20, 20), width=4)
        d.text((8, 8), "top view: +x right, +y up", fill=(0, 0, 0))
        s.text((8, 8), "front view: +x right, +z up", fill=(0, 0, 0))
        return {"top": np.asarray(top), "front": np.asarray(side)}

    def locate(self, name):
        table = {**{k: v for k, v in self.objects.items()}, **{k: np.array([x, y, 0.0]) for k, (x, y) in TRAYS.items()}}
        pos = table.get(name.lower().strip())
        return (None if pos is None else [round(float(v), 3) for v in pos]), sorted(table)

    start_quat = None
    start_joints = None  # and has no joints

    def turn_to(self, quat):  # the mock gripper cannot tilt
        return np.zeros(3)

    def success(self):
        def inside(obj, tray):
            return self.held != obj and np.all(np.abs(self.objects[obj][:2] - TRAYS[tray]) < 0.06)

        return bool(inside("red block", "left tray") and inside("blue block", "right tray"))

    def disturb(self, name):
        if name not in self.objects or name == self.held:
            return False
        self.objects[name][:2] = np.clip(self.objects[name][:2] + [0.07, -0.05], -0.27, 0.27)
        return True

    def make_policy(self):
        return MockPolicy(self)


class MockPolicy:
    """Waypoint follower that understands '[pick up|put] the <colour> block [in the <side> tray]'."""

    def __init__(self, world):
        self.world = world
        self.reset()

    def reset(self):
        self.prompt, self.plan, self.wait = None, [], 0

    def _build(self, prompt):
        text = prompt.lower()
        obj = next((n for n in COLORS if n.split()[0] in text), None)
        tray = next((n for n in TRAYS if n in text), None)
        if obj is None:
            return []  # an instruction it does not understand: the arm just sits there
        x, y, _ = self.world.objects[obj]
        plan = [((x, y, HOVER), -1), ((x, y, GRASP_Z), -1), ((x, y, GRASP_Z), 1), ((x, y, HOVER), 1)]
        if tray:
            tx, ty = TRAYS[tray]
            plan += [((tx, ty, HOVER), 1), ((tx, ty, 0.04), 1), ((tx, ty, 0.04), -1), ((tx, ty, HOVER), -1)]
        return plan

    def action(self, prompt):
        if prompt != self.prompt:
            self.prompt, self.plan, self.wait = prompt, self._build(prompt), 0
        action = np.zeros(7)
        action[6] = 1 if self.world.closed else -1
        if not self.plan:
            return action
        target, grip = self.plan[0]
        error = np.array(target) - self.world.eef
        action[:3] = np.clip(error / self.world.pos_scale, -1, 1)
        if np.linalg.norm(error) < 0.004:
            action[6] = grip
            self.wait += 1
            if self.wait > 6:
                self.plan.pop(0)
                self.wait = 0
        return action
