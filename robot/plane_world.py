"""A toy airplane to assemble, in Isaac Sim: one Franka arm, a table, the parts of robot/plane_parts.py.

Runs in the Python of Isaac Lab (3.11) and must be created on the main thread. The hand is steered like LIBERO's:
seven numbers per step at 20 Hz (move, turn, gripper), so the same policy layout and the same programs fit.

Two things here are rules of this simulator and not physics:
  - tightening: hold the drill's bit on the head of a screw that stands in its hole for one second. The collar
    under the head then stops holding the screw up, it sinks, and the parts it goes through are joined.
  - the joints that hold tightened parts together exist from the start and are only switched on.
"""
import math
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # before numpy loads: see torch.set_num_threads below
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

import plane_parts as P

HOME = [0.0, -0.30, 0.0, -2.30, 0.0, 2.00, 0.785]
DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # hand pointing straight down, fingers opening along y (w, x, y, z)
TCP = 0.107  # from the hand's frame to the point between the fingertips
JOINTS = {  # name: (part held, part it is held to, where the held part sits in the other's frame when joined)
    "base": ("wheel_base", "body", (-P.BODY_ON_BASE[0], -P.BODY_ON_BASE[1], -P.BODY_ON_BASE[2])),
    "wing": ("top_wing", "body", P.WING_ON_BODY),
}
for _s in P.SCREWS:
    for _h, (_x, _y) in P.HOLES.items():
        _top = P.BODY_TOP + (P.WING_THICK if _h == "wing" else 0.0)
        JOINTS[_s + "_" + _h] = (_s, "body", (_x, _y, _top - P.SCREW_SHAFT - P.SCREW_SINK))


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_inv(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def rotate(q, v):
    return quat_mul(quat_mul(q, np.array([0.0, *v])), quat_inv(q))[1:]


def yaw_quat(angle):
    return np.array([math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)])


def yaw_of(q):
    x = rotate(q, [1.0, 0.0, 0.0])
    return math.atan2(x[1], x[0])


def axis_angle(q):
    q = q if q[0] >= 0 else -q
    n = np.linalg.norm(q[1:])
    return np.zeros(3) if n < 1e-9 else q[1:] / n * 2 * math.atan2(n, q[0])


# The drill's bit is under the drill, where neither camera sees it, and how the drill sits in the fingers differs
# by a centimetre or two from one grasp to the next. So the drill is given what a toy drill has: a wide socket.
DRILL_IN = 0.025  # metres from the middle of its stand within which a drill that is let go slides in
DRILL_ON = 0.020  # how far the drill's bit may be off the middle of a screw's head and still turn it
SCREW_IN = 0.012  # metres from a hole's middle within which a screw that is let go slides in
SLIDE_IN = (0.020, 12.0)  # metres and degrees from its seat within which a body or wing that is let go slides in


def state_turn(q):
    """The hand's turn as the policy is told it: axis times angle, as in the LIBERO data. A hand that points down
    is turned by about 180 degrees, and there the shortest-turn form above jumps from one sign to the other with
    the slightest tilt. Here the angle runs through 180 degrees without a jump."""
    q = np.asarray(q, dtype=float)
    q = q if q[1] >= 0 else -q
    return q[1:] / math.sqrt(max(1.0 - q[0] ** 2, 1e-12)) * 2 * math.acos(float(np.clip(q[0], -1, 1)))


def down_quat(yaw):
    """The hand pointing down, turned about the vertical."""
    return quat_mul(yaw_quat(yaw), DOWN)


class PlaneWorld:
    pos_scale = 0.02  # metres asked for by an action of 1.0
    rot_scale = 0.15  # radians, likewise
    hz = 20
    substeps = 10  # physics steps of 1/200 s per control step
    empty_width = 0.002
    low, high = np.array([0.15, -0.55, 0.0]), np.array([0.85, 0.55, 0.75])
    task = ("Assemble the toy airplane from the parts on the table: the body on the wheel base, a tightened screw in "
            "the tail hole, the top wing on the body with its hole toward the nose, a tightened screw in the wing hole.")
    table_z = 0.0

    def __init__(self, seed=0, policy="groot", host="127.0.0.1", port=8005, agent_cameras=True, gpu=0, layout=None):
        from isaaclab.app import AppLauncher

        self.app = AppLauncher(headless=True, enable_cameras=True, device="cuda:%d" % gpu).app
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG

        self.torch = torch
        torch.set_num_threads(1)  # the tensors here are tiny; more threads only spin and starve other simulators
        self.policy_kind, self.host, self.port = policy, host, port
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / (self.hz * self.substeps), device="cpu",
                                                                       render_interval=self.substeps))
        import omni.usd

        self.stage = omni.usd.get_context().get_stage()
        self._build()
        cfg = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="/World/Robot")
        cfg.init_state.joint_pos = dict({"panda_joint%d" % (i + 1): v for i, v in enumerate(HOME)}, **{"panda_finger_joint.*": 0.04})
        # PLANE_FEEL=1: the hand feels what it touches (a contact sensor on the hand and its two fingers), as an
        # arm with torque sensors in its joints would. Off unless asked for: nothing else in the scene changes.
        self.feel = os.environ.get("PLANE_FEEL") == "1"
        if self.feel:
            cfg.spawn = cfg.spawn.replace(activate_contact_sensors=True)
        self.robot = Articulation(cfg)
        if self.feel:
            from isaaclab.sensors import ContactSensor, ContactSensorCfg

            self.touch = ContactSensor(ContactSensorCfg(prim_path="/World/Robot/panda_(hand|leftfinger|rightfinger)", history_length=self.substeps))
        self.parts = {n: RigidObject(RigidObjectCfg(prim_path="/World/Parts/" + n, spawn=None)) for n in P.PARTS}
        lens = sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.05, 4.0))
        old = os.environ.get("PLANE_CAMERAS") == "old"  # the first recordings (data/plane) had a narrower front view
        wide = sim_utils.PinholeCameraCfg(focal_length=24.0 if old else 18.0, focus_distance=400.0, horizontal_aperture=20.955,
                                          clipping_range=(0.05, 4.0))
        kinds = ["rgb", "distance_to_image_plane"]
        big = 512
        self.cams = {
            # Wide enough to keep the hand in the picture when it works at the table's edges.
            # The policy's own two pictures are always drawn at the size it was trained on, never scaled down.
            "agentview": Camera(CameraCfg(prim_path="/World/Cams/agentview", height=256, width=256, data_types=["rgb"], spawn=wide)),
            "wrist": Camera(CameraCfg(
                prim_path="/World/Robot/panda_hand/wrist_cam", height=256, width=256, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.02, 3.0)),
                # Beside the hand, looking at a point 5 cm beyond the fingertips: what is between and below the
                # fingers is in the middle of the picture.
                offset=CameraCfg.OffsetCfg(pos=(0.10, 0.0, -0.04), rot=(-0.70614, 0.03701, 0.03701, -0.70614), convention="ros") if old
                else CameraCfg.OffsetCfg(pos=(0.07, 0.0, 0.0), rot=(0.6916, -0.1471, -0.1471, 0.6916), convention="ros"))),
        }
        self.views = {"agentview": ((1.12, 0.0, 0.80), (0.40, 0.0, 0.02))}
        if agent_cameras:
            # For the agent and for videos: the front view again, larger and with depth, and a view from above.
            self.cams["front"] = Camera(CameraCfg(prim_path="/World/Cams/front", height=big, width=big, data_types=kinds, spawn=wide))
            self.cams["birdview"] = Camera(CameraCfg(prim_path="/World/Cams/birdview", height=big, width=big, data_types=kinds, spawn=lens))
            self.views["front"] = self.views["agentview"]
            self.views["birdview"] = ((0.46, 0.0, 1.25), (0.45, 0.0, 0.0))
            if os.environ.get("PLANE_SIDEVIEW"):  # a third view, from the robot's left, for looking at tests
                self.cams["sideview"] = Camera(CameraCfg(prim_path="/World/Cams/sideview", height=big, width=big, data_types=kinds, spawn=lens))
                self.views["sideview"] = ((0.55, 1.05, 0.60), (0.45, 0.0, 0.03))
        self.sim.reset()
        for name, (eye, at) in self.views.items():
            self.cams[name].set_world_poses_from_view(torch.tensor([eye]), torch.tensor([at]))
        self.arm = self.robot.find_joints("panda_joint.*")[0]
        self.fingers = self.robot.find_joints("panda_finger_joint.*")[0]
        self.hand = self.robot.find_bodies("panda_hand")[0][0]
        self.limits = self.robot.data.joint_pos_limits[0, self.arm].numpy().astype(float)
        self.dt = self.sim.get_physics_dt()
        self.recorder = None
        self.rng = np.random.default_rng(seed)
        self.reset(seed, layout)

    # ---- building the scene ----
    def _build(self):
        from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

        stage = self.stage
        UsdGeom.Xform.Define(stage, "/World")
        def material(path, friction, combine=None):
            m = UsdShade.Material.Define(stage, path)
            api = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
            api.CreateStaticFrictionAttr(friction)
            api.CreateDynamicFrictionAttr(0.9 * friction)
            api.CreateRestitutionAttr(0.0)
            if combine:
                PhysxSchema.PhysxMaterialAPI.Apply(m.GetPrim()).CreateFrictionCombineModeAttr(combine)
            return m

        grip = material("/World/Grip", 1.0)  # parts against fingers and against each other
        # The table is slippery whatever lies on it: a part pushed by one finger then slides instead of tipping over.
        slide = material("/World/Slide", 0.35, "min")

        def shape(path, kind, size, centre, colour, collides, mat=grip):
            if kind == "box":
                g = UsdGeom.Cube.Define(stage, path)
                g.CreateSizeAttr(1.0)
                scale = size
            elif kind == "capsule":
                g = UsdGeom.Capsule.Define(stage, path)
                g.CreateRadiusAttr(size[0])
                g.CreateHeightAttr(size[1] - 2 * size[0])
                g.CreateAxisAttr("Z")
                scale = (1.0, 1.0, 1.0)
            else:
                g = UsdGeom.Cylinder.Define(stage, path)
                g.CreateRadiusAttr(size[0])
                g.CreateHeightAttr(size[1])
                g.CreateAxisAttr("Z")
                scale = (1.0, 1.0, 1.0)
            g.AddTranslateOp().Set(Gf.Vec3d(*centre))
            g.AddScaleOp().Set(Gf.Vec3f(*scale))
            g.CreateDisplayColorAttr([Gf.Vec3f(*colour)])
            if collides:
                UsdPhysics.CollisionAPI.Apply(g.GetPrim())
                PhysxSchema.PhysxCollisionAPI.Apply(g.GetPrim()).CreateContactOffsetAttr(0.002)
                PhysxSchema.PhysxCollisionAPI(g.GetPrim()).CreateRestOffsetAttr(0.0)
                UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
            return g

        shape("/World/Table", "box", (1.10, 1.50, 0.04), (0.45, 0.0, -0.02), (0.80, 0.78, 0.74), True, slide)
        shape("/World/Floor", "box", (6.0, 6.0, 0.02), (0.45, 0.0, -0.80), (0.33, 0.34, 0.36), False)
        shape("/World/Wall", "box", (0.02, 6.0, 3.0), (-0.90, 0.0, 0.6), (0.62, 0.64, 0.66), False)
        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(550.0)
        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(1400.0)
        sun.CreateAngleAttr(2.0)
        sun.AddRotateXYZOp().Set(Gf.Vec3f(-28.0, 18.0, 0.0))
        UsdGeom.Xform.Define(stage, "/World/Parts")
        UsdGeom.Xform.Define(stage, "/World/Cams")
        self.collars = {}
        for i, (name, (shapes, mass)) in enumerate(P.PARTS.items()):
            root = UsdGeom.Xform.Define(stage, "/World/Parts/" + name)
            root.AddTranslateOp().Set(Gf.Vec3d(0.3 + 0.1 * i, 1.5, 0.3))  # anywhere apart; reset() places them
            root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))
            root.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
            UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
            UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(mass)
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(root.GetPrim())
            body.CreateSolverPositionIterationCountAttr(24)
            body.CreateSolverVelocityIterationCountAttr(1)
            body.CreateMaxDepenetrationVelocityAttr(0.5)
            body.CreateSleepThresholdAttr(0.0)
            body.CreateLinearDampingAttr(0.2)
            body.CreateAngularDampingAttr(0.3)
            for k, s in enumerate(shapes):
                g = shape("/World/Parts/%s/s%02d" % (name, k), *s)
                if name.startswith("screw_") and k == P.SCREW_COLLAR:
                    self.collars[name] = UsdPhysics.CollisionAPI(g.GetPrim())
        UsdGeom.Xform.Define(stage, "/World/Joints")
        self.joint_prims = {}
        for name, (child, parent, at) in JOINTS.items():
            j = UsdPhysics.FixedJoint.Define(stage, "/World/Joints/" + name)
            j.CreateBody0Rel().SetTargets([Sdf.Path("/World/Parts/" + parent)])
            j.CreateBody1Rel().SetTargets([Sdf.Path("/World/Parts/" + child)])
            j.CreateLocalPos0Attr(Gf.Vec3f(*at))
            j.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            j.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            j.CreateJointEnabledAttr(False)
            j.CreateExcludeFromArticulationAttr(True)
            self.joint_prims[name] = j

    # ---- a new episode ----
    def layout(self, rng):
        """Where the parts lie at the start: the wheel base in the middle, the rest around it, each with some play."""
        side = 1 if rng.random() < 0.5 else -1
        u = lambda a, b: float(rng.uniform(a, b))  # noqa: E731
        return {
            "wheel_base": (u(0.42, 0.50), u(-0.04, 0.04), math.radians(u(-15, 15))),
            "body": (u(0.56, 0.62), side * u(0.24, 0.32), math.radians(u(-40, 40))),
            "top_wing": (u(0.50, 0.58), -side * u(0.26, 0.32), math.radians(u(-30, 30) + 90 + (180 if rng.random() < 0.5 else 0))),
            "screw_rack": (u(0.27, 0.32), side * u(0.20, 0.30), math.radians(u(-20, 20) + 90)),
            "drill_stand": (u(0.27, 0.32), -side * u(0.20, 0.30), math.radians(u(-20, 20))),
        }

    def reset(self, seed=None, layout=None):
        torch = self.torch
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.seed = seed
        lay = dict(self.layout(self.rng), **(layout or {}))
        for name, j in self.joint_prims.items():
            j.GetJointEnabledAttr().Set(False)
        for c in self.collars.values():
            c.GetCollisionEnabledAttr().Set(True)
        self.joined, self.sinking, self.drive_steps, self.drill_was_back = set(), {}, {}, False
        rack = np.array([lay["screw_rack"][0], lay["screw_rack"][1], 0.0])
        stand = lay["drill_stand"]
        poses = {n: (np.array([x, y, 0.0]), yaw_quat(a)) for n, (x, y, a) in lay.items()}
        for i, s in enumerate(P.SCREWS):
            at = rack + rotate(yaw_quat(lay["screw_rack"][2]), [P.RACK_HOLES[i], 0.0, P.RACK_TOP - P.SCREW_SHAFT])
            poses[s] = (at, yaw_quat(lay["screw_rack"][2]))
        poses["drill"] = (np.array([stand[0], stand[1], P.STAND_TOP - P.DRILL_BIT]), yaw_quat(stand[2]))
        for name, (pos, quat) in poses.items():
            self.set_pose(name, pos, quat)
        q = self.robot.data.default_joint_pos.clone()
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.robot.set_joint_position_target(q)
        self.robot.reset()
        self.grip = -1.0
        for _ in range(8):
            self._physics(None)
        for _ in range(3):
            self._render()
        self.start_position = self.observe()["eef_position"]
        self.start_quat = self.hand_quat()
        self.start_joints = self.joints()
        self.first = {n: self.pose(n) for n in self.parts}
        return lay

    def set_pose(self, name, pos, quat):
        torch = self.torch
        part = self.parts[name]
        part.write_root_pose_to_sim(torch.tensor([[*pos, *quat]], dtype=torch.float32))
        part.write_root_velocity_to_sim(torch.zeros(1, 6))

    # ---- stepping ----
    def _tcp(self):
        d = self.robot.data
        pos, quat = d.body_pos_w[0, self.hand].numpy().astype(float), d.body_quat_w[0, self.hand].numpy().astype(float)
        return pos + rotate(quat, [0.0, 0.0, TCP]), quat

    def _physics(self, goal):
        """One control step of physics. goal: (position, quaternion) for the point between the fingertips, or None."""
        torch = self.torch
        if goal is not None:
            self.robot.set_joint_position_target(torch.tensor(self._ik(goal), dtype=torch.float32)[None], joint_ids=self.arm)
        self.robot.set_joint_position_target(torch.full((1, 2), 0.0 if self.grip > 0 else 0.04), joint_ids=self.fingers)
        self.robot.write_data_to_sim()
        for _ in range(self.substeps):
            self.sim.step(render=False)
        self.robot.update(self.dt * self.substeps)
        if self.feel:
            self.touch.update(self.dt * self.substeps)
        for p in self.parts.values():
            p.update(self.dt * self.substeps)
        self._rules()

    def _ik(self, goal):
        """Joint angles that bring the fingertip point toward a pose: damped least squares. What the seven joints
        have to spare goes into staying near the starting posture, so that the arm does not wander into its limits
        over a long run."""
        pos, quat = self._tcp()
        jac = self.robot.root_physx_view.get_jacobians()[0, self.hand - 1][:, self.arm].numpy().astype(float)
        r = rotate(quat, [0.0, 0.0, TCP])
        jac[:3] += np.cross(jac[3:].T, r).T  # the same for the fingertip point as for the hand's frame
        dx = np.concatenate([np.asarray(goal[0]) - pos, axis_angle(quat_mul(np.asarray(goal[1]), quat_inv(quat)))])
        inv = jac.T @ np.linalg.inv(jac @ jac.T + 1e-4 * np.eye(6))
        q = self.joints()
        rest = np.clip(0.5 * (np.array(HOME) - q), -0.15, 0.15)
        rest[0] = rest[6] = 0.0  # the first and last joints follow the task alone
        step = inv @ dx + (np.eye(7) - inv @ jac) @ rest
        return np.clip(q + step, self.limits[:, 0] + 0.02, self.limits[:, 1] - 0.02)

    def _render(self):
        self.sim.render()
        for c in self.cams.values():
            c.update(self.dt * self.substeps, force_recompute=True)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        if self.recorder is not None:
            a = self.recorder.before(self, a)
        pos, quat = self._tcp()
        turn = a[3:6] * self.rot_scale
        angle = np.linalg.norm(turn)
        dq = np.array([1.0, 0.0, 0.0, 0.0]) if angle < 1e-9 else np.array([math.cos(angle / 2), *(turn / angle * math.sin(angle / 2))])
        self.grip = float(a[6])
        self._physics((pos + a[:3] * self.pos_scale, quat_mul(dq, quat)))
        self._render()

    def step_joints(self, target):
        self.robot.set_joint_position_target(self.torch.tensor(np.asarray(target), dtype=self.torch.float32)[None], joint_ids=self.arm)
        self._physics(None)
        self._render()

    # ---- the two rules: tightening and joining ----
    def hole_state(self, screw):
        """Which hole a screw stands in, and how far its head is above where it ends up: (hole, millimetres) or (None, None)."""
        bpos, bquat = self.pose("body")
        spos, squat = self.pose(screw)
        rel = rotate(quat_inv(bquat), spos - bpos)
        tilt = math.degrees(math.acos(np.clip(np.dot(rotate(squat, [0, 0, 1.0]), rotate(bquat, [0, 0, 1.0])), -1, 1)))
        for hole, (x, y) in P.HOLES.items():
            top = P.BODY_TOP + (P.WING_THICK if hole == "wing" and self.wing_seated() else 0.0)
            up = rel[2] - (top - P.SCREW_SHAFT - P.SCREW_SINK)
            if abs(rel[0] - x) < 0.004 and abs(rel[1] - y) < 0.004 and tilt < 8 and -0.003 < up < 0.016:
                return hole, round(1000 * up, 1)
        return None, None

    def _rel(self, child, parent):
        ppos, pquat = self.pose(parent)
        cpos, cquat = self.pose(child)
        return rotate(quat_inv(pquat), cpos - ppos), quat_mul(quat_inv(pquat), cquat)

    def wing_seated(self):
        rel, q = self._rel("top_wing", "body")
        off = np.abs(rel - np.array(P.WING_ON_BODY))
        return bool(off[0] < 0.006 and off[1] < 0.008 and off[2] < 0.004 and abs(yaw_of(q)) < math.radians(8))

    def wing_backwards(self):
        rel, q = self._rel("top_wing", "body")
        off = np.abs(rel - np.array(P.WING_ON_BODY))
        return bool(off[0] < 0.008 and off[1] < 0.010 and off[2] < 0.006 and abs(abs(yaw_of(q)) - math.pi) < math.radians(10))

    def body_seated(self):
        rel, q = self._rel("body", "wheel_base")
        off = np.abs(rel - np.array(P.BODY_ON_BASE))
        return bool(off[0] < 0.006 and off[1] < 0.006 and off[2] < 0.004 and abs(yaw_of(q)) < math.radians(6))

    def _slide_in(self):
        """Chamfers, as a rule. The parts here are boxes with sharp edges: a body that comes down two millimetres
        off sits on the tray's rim and stays there. A toy's parts have rounded edges and slide into place from a
        centimetre off. So a body or top wing that lies free within SLIDE_IN of its seat, with the hand out of the
        way above it, is moved into the seat over a few steps: first sideways and turning, then down."""
        hand = self._tcp()[0][2]
        for part, parent, seat, seated, top in (("body", "wheel_base", P.BODY_ON_BASE, self.body_seated, 0.055),
                                                ("top_wing", "body", P.WING_ON_BODY, self.wing_seated, 0.040)):
            if seated() or self.grip > 0 or hand < self.pose(part)[0][2] + top:
                continue
            rel, q = self._rel(part, parent)
            off, yaw = rel - np.array(seat), yaw_of(q)
            lean = math.degrees(math.acos(float(np.clip(rotate(q, [0, 0, 1.0])[2], -1, 1))))
            if np.abs(off[:2]).max() > SLIDE_IN[0] or not -0.003 < off[2] < 0.014 or abs(yaw) > math.radians(SLIDE_IN[1]) or lean > 15:
                continue
            ppos, pquat = self.pose(parent)
            if np.abs(off[:2]).max() < 0.002 and abs(yaw) < math.radians(1):
                off, yaw = np.zeros(3), 0.0  # above the seat: down into it
            else:
                off, yaw = np.array([0.6 * off[0], 0.6 * off[1], max(off[2], 0.009)]), 0.6 * yaw  # clear of the rim meanwhile
            self.set_pose(part, ppos + rotate(pquat, np.array(seat) + off), quat_mul(pquat, yaw_quat(yaw)))

    def _screws_in(self):
        """The same for screws: the holes of a toy are countersunk. A screw that has been let go standing within
        SCREW_IN of a hole that no other screw is in or at slides into it. (A hand that carries a screw hides the
        hole from the camera between its fingers, so a policy cannot aim much finer than this.)"""
        if self.grip > 0 or self.observe()["gripper_width"] < 0.035:  # the fingers have to be off its head
            return
        bpos, bquat = self.pose("body")
        where = {s: rotate(quat_inv(bquat), self.pose(s)[0] - bpos) for s in P.SCREWS}
        for screw, rel in where.items():
            squat = self.pose(screw)[1]
            lean = math.degrees(math.acos(float(np.clip(np.dot(rotate(squat, [0, 0, 1.0]), rotate(bquat, [0, 0, 1.0])), -1, 1))))
            if self.hole_state(screw)[0] or lean > 25:  # no waiting for the hand to rise: a screw falls over at once
                continue
            for hole, (x, y) in P.HOLES.items():
                top = P.BODY_TOP + (P.WING_THICK if hole == "wing" and self.wing_seated() else 0.0)
                off = rel[:2] - np.array([x, y])
                others = [o for o, r in where.items() if o != screw and np.linalg.norm(r[:2] - np.array([x, y])) < 0.015 and r[2] > top - 0.09]
                if others or np.linalg.norm(off) > SCREW_IN or not top - P.SCREW_SHAFT - 0.003 < rel[2] < top + 0.02:
                    continue
                if np.linalg.norm(off) < 0.002:  # above the hole: down until the collar sits on the rim
                    new = np.array([x, y, top - P.SCREW_SHAFT + 0.0005])
                else:
                    new = np.array([x + 0.6 * off[0], y + 0.6 * off[1], max(rel[2], top + 0.002)])
                self.set_pose(screw, bpos + rotate(bquat, new), bquat)

    def _drill_in(self):
        """And for the drill: let go upright within DRILL_IN of the middle of its stand, it slides down into it."""
        if self.grip > 0 or self.drill_home() or self.observe()["gripper_width"] < 0.05:  # the fingers have to be off it
            return
        rel, q = self._rel("drill", "drill_stand")
        seat = P.STAND_TOP - P.DRILL_BIT
        lean = math.degrees(math.acos(float(np.clip(rotate(q, [0, 0, 1.0])[2], -1, 1))))
        if np.linalg.norm(rel[:2]) > DRILL_IN or not seat - 0.003 < rel[2] < seat + 0.08 or lean > 25:
            return
        spos, squat = self.pose("drill_stand")
        if np.linalg.norm(rel[:2]) < 0.002:
            new = np.array([0.0, 0.0, seat])
        else:
            new = np.array([0.6 * rel[0], 0.6 * rel[1], max(rel[2], seat + P.DRILL_BIT + 0.002)])
        self.set_pose("drill", spos + rotate(squat, new), quat_mul(squat, yaw_quat(yaw_of(q))))

    def _rules(self):
        self._slide_in()
        self._screws_in()
        self._drill_in()
        dpos, dquat = self.pose("drill")
        upright = np.dot(rotate(dquat, [0, 0, 1.0]), [0, 0, 1.0]) > 0.95
        for screw in P.SCREWS:
            hole, up = self.hole_state(screw)
            key = "%s_%s" % (screw, hole)
            if hole is None or key in self.joined:
                self.drive_steps[screw] = 0
                continue
            spos, squat = self.pose(screw)
            head = spos + rotate(squat, [0.0, 0.0, P.SCREW_HEAD_TOP])
            # on the head, or pressed down beside it (the head stands 20 mm above the part until it is tightened)
            on = upright and np.linalg.norm((dpos - head)[:2]) < DRILL_ON and -0.024 < dpos[2] - head[2] < 0.006
            if screw in self.sinking:
                self.sinking[screw] += 1
                if up < 1.5 or self.sinking[screw] > 2 * self.hz:
                    del self.sinking[screw]
                    self._join(key)
                    if hole == "tail" and self.body_seated():
                        self._join("base")
                    if hole == "wing":
                        if self.wing_seated():
                            self._join("wing")
                        if self.body_seated():
                            self._join("base")
                continue
            self.drive_steps[screw] = self.drive_steps.get(screw, 0) + 1 if on else 0
            if self.drive_steps[screw] >= self.hz:  # one second of drilling
                self.collars[screw].GetCollisionEnabledAttr().Set(False)
                self.sinking[screw] = 0

    def _join(self, name):
        """Switch a joint on, holding the two parts as they are at this moment: no jump into an ideal position."""
        if name in self.joined:
            return
        from pxr import Gf

        child, parent, _ = JOINTS[name]
        pos, quat = self._rel(child, parent)
        j = self.joint_prims[name]
        j.GetLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in pos]))
        j.GetLocalRot0Attr().Set(Gf.Quatf(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])))
        j.GetJointEnabledAttr().Set(True)
        self.joined.add(name)

    def tight(self, hole):
        return any(("%s_%s" % (s, hole)) in self.joined for s in P.SCREWS)

    def success(self):
        """Both screws tight, with the wheel base and the top wing held by them."""
        return bool(self.tight("tail") and self.tight("wing") and {"base", "wing"} <= self.joined)

    # ---- what the server and the programs ask ----
    def pose(self, name):
        d = self.parts[name].data
        return d.root_pos_w[0].numpy().astype(float), d.root_quat_w[0].numpy().astype(float)

    def position(self, name):
        return self.pose(name)[0]

    def names(self):
        return sorted(self.parts)

    def hand_quat(self):
        return self._tcp()[1]

    def turn_to(self, quat):
        """The turn that brings the hand to an orientation, as axis times angle. Normally the short way. A hand that
        points down and has to turn about the vertical goes the long way round when the short way would run joint 7
        (which turns against the hand, and stops at about 2.9) into its limit: there it would stay stuck."""
        quat, now = np.asarray(quat, dtype=float), self.hand_quat()
        short = axis_angle(quat_mul(quat, quat_inv(now)))
        if abs(short[2]) > 0.3 and rotate(quat, [0, 0, 1.0])[2] < -0.95 and rotate(now, [0, 0, 1.0])[2] < -0.95:
            joint, long = self.joints()[6], short[2] - math.copysign(2 * math.pi, short[2])
            if abs(joint - long) < abs(joint - short[2]):
                return np.array([short[0], short[1], long])
        return short

    def joints(self):
        return self.robot.data.joint_pos[0, self.arm].numpy().astype(float)

    def table_height(self):
        return self.table_z

    def observe(self):
        pos, _ = self._tcp()
        width = float(self.robot.data.joint_pos[0, self.fingers].sum())
        return {"eef_position": [round(float(v), 3) for v in pos], "gripper_width": round(width, 4)}

    def state(self):
        """What the policy is given besides pictures: hand position, hand turn as axis-angle, two finger positions."""
        pos, quat = self._tcp()
        f = self.robot.data.joint_pos[0, self.fingers].numpy()
        return np.concatenate([pos, state_turn(quat), [f[0], -f[1]]]).astype(np.float32)

    def picture(self, name, size=None):
        img = self.cams[name].data.output["rgb"][0].cpu().numpy()[..., :3].astype(np.uint8)
        if size and img.shape[0] != size:
            from PIL import Image

            img = np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR))
        return np.ascontiguousarray(img)

    def top_view(self):
        """What a calibrated depth camera above the table gives: colours, depth along the camera's axis in metres, the
        lens matrix, where the camera is and how it is turned (a matrix whose columns are the camera's axes in the
        world: x to the picture's right, y down the picture, z forward)."""
        cam = self.cams["birdview"]
        depth = cam.data.output["distance_to_image_plane"][0].cpu().numpy().astype(np.float32).reshape(cam.data.image_shape)
        eye, target = (np.array(v, dtype=float) for v in self.views["birdview"])  # as the camera was set up
        back = (eye - target) / np.linalg.norm(eye - target)
        right = np.cross([0.0, 0.0, 1.0], back)
        right /= np.linalg.norm(right)
        rot = np.stack([right, -np.cross(back, right), -back], 1)
        return dict(rgb=self.picture("birdview"), depth=depth, K=cam.data.intrinsic_matrices[0].cpu().numpy().astype(float), pos=eye, rot=rot)

    def render(self):
        """What the agent is shown and what goes into videos: the front view at its larger size if there is one."""
        out = {"agentview": self.picture("front" if "front" in self.cams else "agentview"), "wrist": self.picture("wrist")}
        if "birdview" in self.cams:
            out["birdview"] = self.picture("birdview")
        return out

    def held(self):
        """The part between the fingers, if any."""
        obs = self.observe()
        if not self.empty_width <= obs["gripper_width"] < 0.075 or self.grip <= 0:
            return None
        tcp = np.array(self._tcp()[0])
        best = min(P.GRASP, key=lambda n: np.linalg.norm(self.position(n) + rotate(self.pose(n)[1], P.GRASP[n][0]) - tcp))
        d = np.linalg.norm(self.position(best) + rotate(self.pose(best)[1], P.GRASP[best][0]) - tcp)
        return best if d < 0.05 else None

    def push(self):
        """How hard the hand presses sideways against something, in newtons: the contact force on the hand and its
        two fingers taken together, its part level with the table, averaged over the last control step. The two
        fingers squeezing a part cancel each other; what is left is what the hand leans on or shoves. 0 without
        PLANE_FEEL."""
        if not self.feel:
            return 0.0
        net = self.touch.data.net_forces_w_history[0].sum(1).mean(0)  # over the three bodies, then over the physics steps
        return float(self.torch.linalg.norm(net[:2]))

    def trace(self):
        """The simulator's own numbers for one moment, for looking at a run afterwards: hand, fingers, every part."""
        pos, quat = self._tcp()
        r = lambda v: [round(float(x), 4) for x in v]  # noqa: E731
        out = dict(hand=r(pos), yaw=round(float(yaw_of(quat_mul(quat, quat_inv(DOWN)))), 3), width=round(float(self.observe()["gripper_width"]), 4),
                   held=self.held(), parts={n: r(self.pose(n)[0]) + [round(float(yaw_of(self.pose(n)[1])), 3)] for n in self.parts})
        if self.feel:
            out["push"] = round(self.push(), 2)
        return out

    def near_seat(self, name):
        """Whether a part rests so near its place that it slides in by itself once it is let go (the rules above):
        a body or wing on the rim of its seat, a screw on the rim of a free hole, the drill at its stand."""
        if name in ("body", "top_wing"):
            parent, seat = ("wheel_base", P.BODY_ON_BASE) if name == "body" else ("body", P.WING_ON_BODY)
            rel, q = self._rel(name, parent)
            off = rel - np.array(seat)
            lean = math.degrees(math.acos(float(np.clip(rotate(q, [0, 0, 1.0])[2], -1, 1))))
            return bool(np.abs(off[:2]).max() < SLIDE_IN[0] and -0.003 < off[2] < 0.014 and abs(yaw_of(q)) < math.radians(SLIDE_IN[1]) and lean < 15)
        if name == "drill":
            rel, q = self._rel("drill", "drill_stand")
            seat = P.STAND_TOP - P.DRILL_BIT
            lean = math.degrees(math.acos(float(np.clip(rotate(q, [0, 0, 1.0])[2], -1, 1))))
            return bool(np.linalg.norm(rel[:2]) < DRILL_IN and seat - 0.003 < rel[2] < seat + 0.08 and lean < 25)
        if name in P.SCREWS:
            bpos, bquat = self.pose("body")
            rel = rotate(quat_inv(bquat), self.pose(name)[0] - bpos)
            lean = math.degrees(math.acos(float(np.clip(np.dot(rotate(self.pose(name)[1], [0, 0, 1.0]), rotate(bquat, [0, 0, 1.0])), -1, 1))))
            for hole, (x, y) in P.HOLES.items():
                top = P.BODY_TOP + (P.WING_THICK if hole == "wing" and self.wing_seated() else 0.0)
                free = not any(o != name and self.hole_state(o)[0] == hole for o in P.SCREWS)
                if free and lean < 25 and math.hypot(rel[0] - x, rel[1] - y) < SCREW_IN and top - P.SCREW_SHAFT - 0.003 < rel[2] < top + 0.02:
                    return hole
        return False

    def untidy(self):
        """What tidy() would set right: screws that lean or lie somewhere, and the drill if it has fallen."""
        held, where = self.held(), {n: o["where"] for n, o in self.describe()["objects"].items()}
        out = [s for s in P.SCREWS if s != held and not where[s].startswith("in the ")]
        out += ["drill"] * (held != "drill" and rotate(self.pose("drill")[1], [0, 0, 1.0])[2] < 0.9)
        return out + [n for n in ("body", "top_wing") if n != held and rotate(self.pose(n)[1], [0, 0, 1.0])[2] < 0.5]  # on its side

    def tidy(self):
        """For recording and for tests, never for the agent: what a person at the table would set right by hand.
        Screws that lean or lie go back upright into free holes of the rack, a fallen drill into its stand, and a
        body or wing that lies on its side goes back to where it lay at the start.
        The hand should be out of the way above the table before this is called."""
        things = self.untidy()
        (rpos, rquat), (spos, squat) = self.pose("screw_rack"), self.pose("drill_stand")
        holes = [rpos + rotate(rquat, [x, 0.0, P.RACK_TOP - P.SCREW_SHAFT]) for x in P.RACK_HOLES]
        for s in things:
            if s in ("body", "top_wing"):  # back to where it lay at the start, which is free
                self.set_pose(s, *self.first[s])
            elif s == "drill":
                self.set_pose("drill", spos + rotate(squat, [0.0, 0.0, P.STAND_TOP - P.DRILL_BIT]), squat)
            else:
                taken = [self.pose(o)[0][:2] for o in P.SCREWS if o != s]
                self.set_pose(s, max(holes, key=lambda h: min(np.linalg.norm(h[:2] - t) for t in taken)), rquat)
        return things

    def drill_home(self):
        stand = self._rel("drill", "drill_stand")[0]
        lean = math.degrees(math.acos(np.clip(rotate(self.pose("drill")[1], [0, 0, 1.0])[2], -1, 1)))
        return bool(np.linalg.norm(stand[:2]) < 0.012 and abs(stand[2] - (P.STAND_TOP - P.DRILL_BIT)) < 0.006 and lean < 10)

    def placed(self, name):
        """Whether a part is where the assembly wants it, so that a hand that still holds it only has to let go."""
        if name == "body":
            return self.body_seated()
        if name == "top_wing":
            return self.wing_seated()
        if name in P.SCREWS:
            return self.hole_state(name)[0] is not None
        return name == "drill" and self.drill_home()

    def describe(self):
        """The assembly as the simulator knows it. A stand-in for looking closely."""
        held, out = self.held(), {}
        for name in ("wheel_base", "body", "top_wing") + P.SCREWS + ("drill",):
            pos, quat = self.pose(name)
            lean = math.degrees(math.acos(np.clip(rotate(quat, [0, 0, 1.0])[2], -1, 1)))
            where = "on the table"
            if name == "body":
                where = "in the tray of the wheel base" if self.body_seated() else where
                if not self.body_seated() and np.linalg.norm(self._rel("body", "wheel_base")[0][:2]) < 0.08:
                    where = "on the wheel base but not down in its tray"
            elif name == "top_wing":
                if self.wing_seated():
                    where = "on the body between the ridges, hole toward the nose"
                elif self.wing_backwards():
                    where = "on the body but BACKWARDS: its hole is toward the tail"
                elif np.linalg.norm(self._rel("top_wing", "body")[0][:2] - np.array(P.WING_ON_BODY[:2])) < 0.06 and pos[2] > 0.05:
                    where = "on the body but not down between the ridges"
            elif name.startswith("screw"):
                hole, up = self.hole_state(name)
                rack = self._rel(name, "screw_rack")[0]
                if hole:
                    done = ("%s_%s" % (name, hole)) in self.joined
                    where = "in the %s hole, %s" % (hole, "tightened" if done else "not tightened: its head stands %d mm high" % round(up))
                elif abs(rack[1]) < 0.008 and abs(rack[0]) < 0.06 and abs(rack[2] - (P.RACK_TOP - P.SCREW_SHAFT)) < 0.006 and lean < 10:
                    where = "in the screw rack"
                elif lean > 45:
                    where = "lying on the table"
            elif name == "drill":
                if self.drill_home():
                    where = "in the drill stand"
                elif lean > 45:
                    where = "lying on the table"
            if name == held:
                where = "held by the gripper"
            out[name] = dict(position=[round(float(v), 3) for v in pos], leans_degrees=int(round(lean)), where=where)
        return dict(objects=out, joined=sorted(self.joined),
                    assembled=dict(body_in_tray=self.body_seated(), tail_screw_tight=self.tight("tail"),
                                   wing_on_body=self.wing_seated(), wing_screw_tight=self.tight("wing")))

    def locate(self, name):
        key = name.strip().lower().replace(" ", "_")
        names = self.names() + ["tail_hole", "wing_hole"]
        if key in ("tail_hole", "wing_hole"):
            bpos, bquat = self.pose("body")
            x, y = P.HOLES[key[:-5]]
            top = P.BODY_TOP + (P.WING_THICK if key == "wing_hole" and self.wing_seated() else 0.0)
            return [round(float(v), 3) for v in bpos + rotate(bquat, [x, y, top])], names
        if key not in self.parts:
            return None, names
        return [round(float(v), 3) for v in self.position(key)], names

    def at_rest(self):
        return self.success()

    @property
    def sentences(self):
        """What the policy can be told."""
        import plane_programs as pp

        return list(dict.fromkeys(sentence for _, sentence in pp.STAGES)) + [pp.WHOLE]

    def progress(self):
        """Which stages of the assembly hold now. "The drill is back" after the tail screw stays true when the
        drill is taken out again for the wing screw: it is noted once it has held."""
        import plane_programs as pp

        now = {key: bool(pp.stage_done(self, key)) for key, _ in pp.STAGES}
        if now["tail_drill"]:
            self.drill_was_back = True
        now["tail_drill"] = bool(self.drill_was_back and self.tight("tail"))
        return now

    def stage_of(self, prompt):
        """The stage a sentence stands for. Two stages share "put the drill back": the first that does not hold."""
        import plane_programs as pp

        keys = [key for key, sentence in pp.STAGES if sentence == prompt.strip().lower().rstrip(".")]
        now = self.progress() if len(keys) > 1 else {}
        return next((k for k in keys if not now.get(k)), keys[-1] if keys else None)

    def disturb(self, name, to=None, lying=None, side=None, quat=None):
        """For tests: knock a part a few centimetres aside, or put it at a place (x, y, z); lying: tipped over
        forward, its upright axis pointing this way in the table's plane (radians), as a fallen screw lies;
        side: rolled a quarter turn about its own long axis, which points this way, as a body on its side;
        quat: any turn (w, x, y, z)."""
        pos, quat = self.pose(name)
        if to is None:
            self.set_pose(name, pos + np.array([0.03, 0.03, 0.02]), quat)
        else:
            quarter = math.cos(math.pi / 4)
            if lying is not None:
                quat = quat_mul(yaw_quat(float(lying)), np.array([quarter, 0.0, quarter, 0.0]))
            if side is not None:
                quat = quat_mul(yaw_quat(float(side)), np.array([quarter, quarter, 0.0, 0.0]))
            self.set_pose(name, np.array(to, dtype=float), np.array(quat, dtype=float))
        return True

    def make_policy(self):
        import plane_policy

        return plane_policy.make(self)
