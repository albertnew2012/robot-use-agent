"""LIBERO simulator plus a pi0.5 policy served by openpi-pytorch (scripts/serve.py --config pi05_libero).

Follows openpi-pytorch's examples/libero/main.py for preprocessing and wire protocol, and runs in that
repo's Python 3.8 LIBERO venv. Not compatible with the JAX openpi server, which greets with metadata.
"""
import collections
import math
import pathlib
import time

import msgpack
import msgpack_numpy
import numpy as np
import websockets.sync.client
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image
from robosuite.utils import transform_utils as T

DUMMY = [0.0] * 6 + [-1.0]


def _thin(points, cell):
    """Keep one point per cell of a grid."""
    k = np.round(points / cell).astype(np.int64) + 5000
    return points[np.unique(k[:, 0] * 10 ** 8 + k[:, 1] * 10 ** 4 + k[:, 2], return_index=True)[1]]


class LiberoWorld:
    pos_scale = 0.05  # metres asked of the OSC controller by an action of 1.0
    rot_scale = 0.5  # radians, likewise
    hz = 20
    # Measured: 0.002 closed on nothing, 0.005 to 0.009 holding the thin rim of the bowl.
    empty_width = 0.0035
    low, high = np.array([-1.0, -1.0, 0.0]), np.array([1.0, 1.0, 1.8])

    def __init__(self, suite="libero_goal", task_id=0, episode=0, resets=1, seed=7, sentence=None, host="127.0.0.1", port=8000,
                 policy="pi05"):
        bench = benchmark.get_benchmark_dict()[suite]()
        task = bench.get_task(task_id)
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        self.task = sentence or task.language
        # A supervised run lasts much longer than one benchmark episode, so lift the horizon.
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(bddl), camera_heights=256, camera_widths=256, horizon=10**7
        )
        self.env.seed(seed)
        # Each reset draws a new fixture layout, which set_init_state does not undo. To replay episode k of
        # an evaluation, reset as often as that evaluation had by then.
        for _ in range(resets):
            self.env.reset()
        self.obs = self.env.set_init_state(bench.get_task_init_states(task_id)[episode])
        for _ in range(10):  # let objects settle
            self.step(DUMMY)
        self.start_position = self.observe()["eef_position"]
        self.start_quat = np.array(self.obs["robot0_eef_quat"])
        self.start_obs = {k: np.array(v) for k, v in self.obs.items() if k.endswith(("_quat", "_pos"))}
        self.start_joints = self.joints()
        self.policy_kind = policy
        self.host, self.port, self.shapes = host, port, {}

    # ---- what the programs need to know; cameras.py answers the same questions from pictures ----
    def position(self, name):
        return np.array(self.obs[name + "_pos"])

    def foot(self, name):
        return self.position(name)[:2]

    def first_position(self, name):
        return self.start_obs[name + "_pos"]

    def hand_quat(self):
        return np.array(self.obs["robot0_eef_quat"])

    def base(self):
        return np.array(self.env.sim.data.get_body_xpos("robot0_base")[:2])

    def fixtures(self):
        return list(self.env.env.fixtures_dict)

    def look(self, prompts=()):
        """Nothing to do: the simulator always knows. The camera world takes pictures here."""

    def attach(self, name):
        pass

    def detach(self):
        pass

    def lean(self, name):
        """How far an object leans from the way it stood at the start: (axis, angle in radians)."""
        key = name + "_quat"
        first = T.quat2mat(self.start_obs[key]).T @ np.array([0.0, 0.0, 1.0])
        own = np.zeros(3)  # which of its own axes pointed up, even if it did not start quite level
        own[np.abs(first).argmax()] = np.sign(first[np.abs(first).argmax()])
        up = T.quat2mat(self.obs[key]) @ own
        axis = np.cross([0.0, 0.0, 1.0], up)
        size = np.linalg.norm(axis)
        return (axis / size if size > 1e-6 else np.array([1.0, 0.0, 0.0])), math.atan2(size, float(up[2]))

    def lying_direction(self, name):
        """Where the top of an object points now."""
        axis, angle = self.lean(name)
        return T.quat2mat(np.append(axis * math.sin(angle / 2), math.cos(angle / 2))) @ np.array([0.0, 0.0, 1.0])

    def hand_direction(self):
        """Where the fingers point."""
        now = T.quat2mat(np.array(self.obs["robot0_eef_quat"])) @ T.quat2mat(self.start_quat).T
        return now @ np.array([0.0, 0.0, -1.0])

    def level_quat(self, name, heading):
        """Hand orientation that stands a held object upright with the fingers pointing towards `heading`."""
        quat = self.upright_quat(name)
        way = T.quat2mat(quat) @ T.quat2mat(self.start_quat).T @ np.array([0.0, 0.0, -1.0])
        return self.turned(quat, heading - math.atan2(way[1], way[0]))

    def turn_from_start(self, name):
        """How far a standing object is turned about the vertical, compared with the start."""
        r = T.quat2mat(self.start_obs[name + "_quat"]) @ T.quat2mat(self.obs[name + "_quat"]).T
        return math.atan2(r[1, 0] - r[0, 1], r[0, 0] + r[1, 1])

    def upright_quat(self, name):
        """Gripper orientation that would stand a held object upright."""
        axis, angle = self.lean(name)
        back = np.append(-axis * math.sin(angle / 2), math.cos(angle / 2))
        return T.quat_multiply(back, np.array(self.obs["robot0_eef_quat"]))

    # ---- geometry: what SAM3 plus depth would have to estimate on a real robot ----
    def regions(self):
        """Named places on fixtures and containers: centre and half size, e.g. a burner or a compartment."""
        e, sim = self.env.env, self.env.sim
        out = {}
        for name, site in e.object_sites_dict.items():
            if not name.endswith(("_region", "_top_side")) or name not in sim.model.site_names:
                continue
            if not any(name.startswith(n) for n in list(e.fixtures_dict) + list(e.objects_dict)):
                continue  # start areas on the table, not real places
            size = np.abs(sim.data.get_site_xmat(name) @ np.asarray(site.size, dtype=float))
            out[name] = (np.array(sim.data.get_site_xpos(name)), size)
        return out

    def points(self, name):
        """Points on the collision surface of an object, world frame."""
        m, d = self.env.sim.model, self.env.sim.data
        if name not in self.shapes:  # shapes are rigid: work them out once, thinned, in each part's own frame
            self.shapes[name] = [(g, _thin(p, 0.004)) for g, p in self._parts(name)]
        if not self.shapes[name]:  # nothing that can be touched
            return np.array([d.body_xpos[i] for i in range(m.nbody) if str(m.body_id2name(i)).startswith(name)])
        return np.concatenate([p @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, p in self.shapes[name]])

    def _parts(self, name):
        m = self.env.sim.model
        grid = np.linspace(-1, 1, 9)
        cube = np.array([(a, b, c) for a in grid for b in grid for c in grid if max(abs(a), abs(b), abs(c)) == 1])
        t = np.array([(a, b, 5 - a - b) for a in range(6) for b in range(6 - a)]) / 5.0
        out = []
        for g in range(m.ngeom):
            body = m.body_id2name(m.geom_bodyid[g])
            if not body or not body.startswith(name) or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            kind, size = m.geom_type[g], m.geom_size[g]
            if kind == 7:  # mesh
                k = m.geom_dataid[g]
                vert = m.mesh_vert[m.mesh_vertadr[k]: m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                face = m.mesh_face[m.mesh_faceadr[k]: m.mesh_faceadr[k] + m.mesh_facenum[k]]
                local = np.einsum("tk,fkc->ftc", t, vert[face]).reshape(-1, 3)
            elif kind == 6:  # box
                local = cube * size
            else:  # sphere, capsule, cylinder: close enough as its bounding box
                local = cube * np.array([size[0], size[0], size[1] + (size[0] if kind == 3 else 0) if kind != 2 else size[0]])
            out.append((g, local))
        return out

    def cloud(self, names, cell=0.006):
        """Thinned surface points of several objects or fixtures."""
        p = np.concatenate([self.points(n) for n in names] or [np.zeros((0, 3))])
        return _thin(p, cell)

    def tilt(self, name, angle):
        """Rotation that leans the hand outwards, away from the robot, so that it reaches further."""
        out = self.position(name)[:2] - self.base()
        out = out / np.linalg.norm(out)
        return np.array([out[1] * math.sin(angle / 2), -out[0] * math.sin(angle / 2), 0.0, math.cos(angle / 2)])

    def grasp_plans(self, name, tilt=0.0):
        """Ways to hold an object, best first: dicts with score, spot, turn, width, hand orientation and direction.

        Tries many positions and turns, and keeps those where the closed fingers have something between them,
        and the open fingers and the hand touch neither the object nor its surroundings. With a tilt, everything is
        looked at in a tilted frame, in which the hand again comes straight from above.
        """
        lean = self.tilt(name, tilt)
        frame, origin = T.quat2mat(lean), self.position(name)
        own = (self.cloud([name]) - origin) @ frame
        around = [n for n in self.names() + self.fixtures() if n != name]
        grid = np.linspace(-0.25, 0.25, 34)
        table = np.array([(origin[0] + a, origin[1] + b, self.table_height()) for a in grid for b in grid])
        other = (np.concatenate([self.cloud(around), table]) - origin) @ frame
        other = other[np.linalg.norm(other[:, :2] - own[:, :2].mean(0), axis=1) < 0.25]
        everything = np.concatenate([own, other])
        middle, top, floor = (own[:, :2].min(0) + own[:, :2].max(0)) / 2, own[:, 2].max(), own[:, 2].min()
        rng = np.random.RandomState(0)
        seeds = np.concatenate([[middle], own[rng.permutation(len(own))[:70], :2]])
        plans = []
        # The fingertips reach about 1 cm below the grip, so it has to stay that far above the table.
        for z in sorted({max(top - d, floor + 0.0125) for d in (0.006, 0.015, 0.025, 0.04, 0.06, 0.08)}):
            for turn in np.radians(np.arange(-60, 91, 15)):
                close, side = np.array([-math.sin(turn), math.cos(turn)]), np.array([math.cos(turn), math.sin(turn)])
                own_c, own_s = own[:, :2] @ close, own[:, :2] @ side
                all_c, all_s = everything[:, :2] @ close, everything[:, :2] @ side
                level = np.abs(own[:, 2] - z) < 0.01
                for seed in seeds:
                    c, s = seed @ close, seed @ side
                    near = level & (np.abs(own_s - s) < 0.009) & (np.abs(own_c - c) < 0.036)
                    if near.sum() < 3:
                        continue
                    low, high = own_c[near].min(), own_c[near].max()
                    c = (low + high) / 2
                    if high - low > 0.066:
                        continue
                    dc, ds = np.abs(all_c - c), np.abs(all_s - s)
                    fingers = (dc > 0.036) & (dc < 0.066) & (ds < 0.013) & (everything[:, 2] > z - 0.0105)
                    hand = (dc < 0.105) & (ds < 0.035) & (everything[:, 2] > z + 0.045)
                    if fingers.any() or hand.any():
                        continue
                    spot = c * close + s * side
                    off = np.linalg.norm(spot - middle)
                    score = 2 * off + 0.015 * abs(turn) - 0.6 * min(top - z, 0.04) + 0.3 * max(0, high - low - 0.055)
                    plans.append(dict(score=score, spot=frame @ [spot[0], spot[1], z] + origin, turn=float(turn),
                                      width=float(high - low), way=frame @ [0.0, 0.0, -1.0], tilt=tilt,
                                      quat=T.quat_multiply(lean, self.turned(self.start_quat, turn))))
        plans.sort(key=lambda p: p["score"])
        return plans

    def turned(self, quat, angle):
        """An orientation turned about the vertical."""
        return T.quat_multiply(np.array([0, 0, math.sin(angle / 2), math.cos(angle / 2)]), np.asarray(quat))

    def long_axis(self, name):
        """Direction (angle) of an object's longer side seen from above, and how elongated it is."""
        xy = self.points(name)[:, :2]
        best = min(np.linspace(0, math.pi, 37)[:-1], key=lambda a: np.ptp(xy @ [-math.sin(a), math.cos(a)]))
        return best, np.ptp(xy @ [math.cos(best), math.sin(best)]) / np.ptp(xy @ [-math.sin(best), math.cos(best)])

    def drawers(self):
        """Every sliding drawer: which way it opens, how far it is open (0 to 1), and the middle of its handle."""
        m, d, out = self.env.sim.model, self.env.sim.data, {}
        for j in m.joint_names:
            i = m.joint_name2id(j)
            fixture = next((f for f in self.env.env.fixtures_dict if j.startswith(f)), None)
            if fixture is None or m.jnt_type[i] != 2:
                continue
            body = m.jnt_bodyid[i]
            low, high = m.jnt_range[i]
            far = low if abs(low) > abs(high) else high
            way = d.xmat[body].reshape(3, 3) @ m.jnt_axis[i] * np.sign(far)
            p = self.points(m.body_id2name(body))
            reach = p @ way
            grip = p[reach > reach.max() - 0.012]
            level = next((w for w in ("top", "middle", "bottom") if w in j), j)
            out["%s_%s_region" % (fixture, level)] = dict(
                way=way, open=float(np.clip(d.qpos[m.jnt_qposadr[i]] / far, 0, 1)), travel=abs(far),
                handle=(grip.min(0) + grip.max(0)) / 2)
        return out

    def facing(self, way, flat):
        """Hand orientations for reaching along `way`, level or slanting down. The fingers open sideways if flat, else
        up and down."""
        a0, c0 = np.array([0.0, 0, -1]), np.array([0.0, 1, 0])
        frame = lambda a, c: np.stack([a, c, np.cross(a, c)], 1)
        way = np.asarray(way, dtype=float) / np.linalg.norm(way)
        side = np.cross([0.0, 0, 1], way) if flat else np.array([0.0, 0, 1]) - way[2] * way
        side = side / np.linalg.norm(side)
        options = [T.quat_multiply(T.mat2quat(frame(way, c) @ frame(a0, c0).T), self.start_quat) for c in (side, -side)]
        return sorted(options, key=lambda q: round(float(np.linalg.norm(_rotation(q, self.start_quat))), 1))

    def describe(self):
        """What stands where: a measured stand-in for looking closely."""
        box = {n: (lambda p: (p.min(0), p.max(0)))(self.points(n)) for n in self.names()}
        out, hand, width = {}, self.observe()["eef_position"], self.observe()["gripper_width"]
        reach = {n: np.linalg.norm(self.points(n) - hand, axis=1).min() for n in self.names()}
        nearest = min(reach, key=reach.get)
        held = nearest if self.empty_width <= width < 0.07 and reach[nearest] < 0.03 else None
        for n in self.names():
            at, low = np.array(self.obs[n + "_pos"]), box[n][0][2]
            spots = []
            for m, (a, b) in box.items():
                if m != n and np.all(np.abs(at[:2] - (a + b)[:2] / 2) < (b - a)[:2] * 0.4) and a[2] + 0.004 < low < b[2] + 0.02:
                    spots.append(m)
            for m, (centre, half) in self.regions().items():
                if not m.startswith(n) and np.all(np.abs(at[:2] - centre[:2]) < half[:2]) and -0.03 < low - (centre[2] - half[2]) < 2 * half[2] + 0.06:
                    spots.append(m)
            out[n] = dict(position=at.round(3).tolist(), leans_degrees=int(round(math.degrees(self.lean(n)[1]))),
                          on_or_in=spots or ["table or other surface"])
            if n == held:
                out[n]["on_or_in"] = ["held by the gripper" + (", above or partly in " + ", ".join(spots) if spots else "")]
        drawers = {n: "%d%% open" % round(100 * d["open"]) for n, d in self.drawers().items()}
        return dict(objects=out, drawers=drawers, places=sorted(self.regions()))

    def table_height(self):
        return min(self.points(n)[:, 2].min() for n in self.names())

    def turn_to(self, quat):
        """World-frame rotation (axis-angle) that brings the gripper to an orientation."""
        return _rotation(quat, self.obs["robot0_eef_quat"])

    def step(self, action):
        self.obs = self.env.step(np.asarray(action, dtype=float).tolist())[0]

    def joints(self):
        robot = self.env.env.robots[0]
        return np.array(self.env.sim.data.qpos[robot._ref_joint_pos_indexes])

    def joint_margin(self):
        """How far the closest arm joint is from its limit, in radians."""
        robot, m = self.env.env.robots[0], self.env.sim.model
        limits = np.array([m.jnt_range[m.joint_name2id(j)] for j in robot.robot_joints])
        q = self.joints()
        return float(np.minimum(q - limits[:, 0], limits[:, 1] - q).min())

    def step_joints(self, target):
        """One control step of joint PD control, instead of the hand-position controller. A fully stretched arm
        cannot be bent again by hand-position commands; this can. The gripper keeps its last command."""
        e, sim = self.env.env, self.env.sim
        robot = e.robots[0]
        arm, vel = robot._ref_joint_actuator_indexes, robot._ref_joint_vel_indexes
        for _ in range(int(round(e.control_timestep / e.model_timestep))):
            sim.forward()
            torque = 600 * (target - self.joints()) - 50 * sim.data.qvel[vel] + sim.data.qfrc_bias[vel]
            sim.data.ctrl[arm] = np.clip(torque, *np.array(sim.model.actuator_ctrlrange[arm]).T)
            sim.step()
            e._update_observables()
        self.obs = e._get_observations()

    def observe(self):
        q = self.obs["robot0_gripper_qpos"]
        return {
            "eef_position": [round(float(v), 3) for v in self.obs["robot0_eef_pos"]],
            "gripper_width": round(float(abs(q[0] - q[1])), 4),
        }

    def render(self):
        # Upright views for the agent. The policy gets the 180-degree rotation it was trained on.
        return {
            "agentview": np.ascontiguousarray(self.obs["agentview_image"][::-1]),
            "wrist": np.ascontiguousarray(self.obs["robot0_eye_in_hand_image"][::-1]),
        }

    def locate(self, name):
        """Privileged simulator state. A stand-in for SAM3 plus depth, not available on a real robot."""
        names, regions = self.names(), self.regions()
        key = name.strip().replace(" ", "_")
        if key in regions:
            return [round(float(v), 3) for v in regions[key][0]], names + sorted(regions)
        if key not in names:
            return None, names + sorted(regions)
        return [round(float(v), 3) for v in self.obs[key + "_pos"]], names + sorted(regions)

    def names(self):
        """The movable objects."""
        return sorted(
            k[:-4] for k in self.obs if k.endswith("_pos") and not k.startswith("robot0") and "_to_" not in k
        )

    def success(self):
        return bool(self.env.check_success())

    def at_rest(self):
        """The goal, judged on the scene as it stands. LIBERO's own check for "in" compares an object's origin with
        the region, which for a book standing on the floor of its compartment is true only while it is lowered."""
        e, objects = self.env.env, self.describe()["objects"]
        return all(
            g[2] in objects[g[1]]["on_or_in"] or e._eval_predicate(g) if g[0] == "in" else e._eval_predicate(g)
            for g in e.parsed_problem["goal_state"])

    def disturb(self, name):
        return False  # not implemented for LIBERO

    def make_policy(self):
        return {"pi05": Pi05Policy, "groot": GrootPolicy}[self.policy_kind](self, self.host, self.port)


def _rotation(target, start):
    """World-frame rotation (axis-angle) from one orientation to another."""
    quat = T.quat_multiply(np.asarray(target), T.quat_inverse(np.array(start)))
    return _axis_angle(quat if quat[3] >= 0 else -quat)


def _axis_angle(quat):
    w = min(1.0, max(-1.0, float(quat[3])))
    den = math.sqrt(1.0 - w * w)
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return np.asarray(quat[:3]) * 2.0 * math.acos(w) / den


def _prep(img, size=224):
    """Rotate 180 degrees as in training, then resize. LIBERO frames are square, so no padding is needed."""
    img = np.ascontiguousarray(img[::-1, ::-1])
    assert img.shape[0] == img.shape[1], img.shape
    return np.asarray(Image.fromarray(img).resize((size, size), resample=Image.BILINEAR))


class PolicyClient:
    """Observation dict out, action chunk back, as msgpack-numpy over a websocket."""

    def __init__(self, host, port, wait=30):
        start = time.time()
        while True:
            try:
                self.conn = websockets.sync.client.connect("ws://%s:%d" % (host, port), max_size=None)
                return
            except OSError as e:
                if time.time() - start > wait:
                    raise RuntimeError("policy server not reachable on port %d: %s" % (port, e))
                time.sleep(1)

    def infer(self, obs):
        self.conn.send(msgpack.packb(obs, default=msgpack_numpy.encode, use_bin_type=True))
        return msgpack.unpackb(self.conn.recv(timeout=30), object_hook=msgpack_numpy.decode, raw=False)["actions"]


class Pi05Policy:
    REPLAN = 5  # actions used from each answer, as in the policy's own evaluation
    prep = staticmethod(_prep)

    def __init__(self, world, host, port):
        self.world = world
        self.client = PolicyClient(host, port)
        self.reset()

    def reset(self):
        self.prompt, self.plan = None, collections.deque()

    def action(self, prompt):
        if prompt != self.prompt:
            self.prompt, self.plan = prompt, collections.deque()
        if not self.plan:
            obs = self.world.obs

            state = np.concatenate(
                (obs["robot0_eef_pos"], _axis_angle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
            )
            chunk = self.client.infer(
                {
                    "observation/image": self.prep(obs["agentview_image"]),
                    "observation/wrist_image": self.prep(obs["robot0_eye_in_hand_image"]),
                    "observation/state": state,
                    "prompt": prompt,
                }
            )
            self.plan.extend(chunk[: self.REPLAN])
        return self.plan.popleft()


class GrootPolicy(Pi05Policy):
    """GR00T N1.7 from robot/groot_server.py: the same protocol, but full 256 pixel pictures and 8 actions at a time."""
    REPLAN = 8
    prep = staticmethod(lambda img: np.ascontiguousarray(img[::-1, ::-1]))
