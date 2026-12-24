"""The learned policies for the toy airplane, and a scripted stand-in.

GrootPlanePolicy: GR00T N1.7, fine-tuned, behind robot/groot_server.py.
SmallPlanePolicy: the small policy of robot/small_policy.py, in the simulator's own process.
ScriptedPolicy:   the programs themselves, with slips, for testing the agent loop without a trained policy.

The pictures, the state and the action are laid out as for LIBERO (two 256 pixel pictures, hand position and turn,
two fingers; seven numbers back), so the same server and the same embodiment tag serve both.
The Isaac Python has no msgpack_numpy, so the few lines of it that this needs are here.
"""
import collections
import os
import time

import msgpack
import numpy as np
import websockets.sync.client


def _pack(obj):
    if isinstance(obj, np.ndarray):
        return {b"nd": True, b"type": obj.dtype.str, b"kind": b"", b"shape": obj.shape, b"data": obj.tobytes()}
    if isinstance(obj, (np.bool_, np.number)):
        return {b"nd": False, b"type": obj.dtype.str, b"data": obj.tobytes()}
    return obj


def _unpack(obj):
    if b"nd" in obj:
        if obj[b"nd"]:
            return np.frombuffer(obj[b"data"], dtype=np.dtype(obj[b"type"])).reshape(obj[b"shape"])
        return np.frombuffer(obj[b"data"], dtype=np.dtype(obj[b"type"]))[0]
    return obj


class GrootPlanePolicy:
    REPLAN = 8  # actions carried out from each answer of 16

    def __init__(self, world, host, port, wait=60):
        self.world, self.address = world, "ws://%s:%d" % (host, port)
        self._connect(wait)
        self.reset()

    def _connect(self, wait=60):
        start = time.time()
        while True:
            try:
                self.conn = websockets.sync.client.connect(self.address, max_size=None)
                return
            except OSError as e:
                if time.time() - start > wait:
                    raise RuntimeError("policy server not reachable at %s: %s" % (self.address, e))
                time.sleep(1)

    def reset(self):
        self.prompt, self.plan = None, collections.deque()

    def _ask(self, obs):
        for again in (False, True):
            try:
                self.conn.send(msgpack.packb(obs, default=_pack, use_bin_type=True))
                return msgpack.unpackb(self.conn.recv(timeout=60), object_hook=_unpack, raw=False)
            except Exception:  # noqa: BLE001  the policy server was started anew (another checkpoint): connect again
                if again:
                    raise
                self._connect()

    def action(self, prompt):
        if prompt != self.prompt:
            self.prompt, self.plan = prompt, collections.deque()
        if not self.plan:
            w = self.world
            obs = {"observation/image": w.picture("agentview", 256), "observation/wrist_image": w.picture("wrist", 256),
                   "observation/state": w.state(), "prompt": prompt}
            self.plan.extend(np.asarray(self._ask(obs)["actions"])[: self.REPLAN])
        return self.plan.popleft()


class SmallPlanePolicy:
    """The small policy: asked for the next 24 actions, of which the first REPLAN are carried out."""

    REPLAN = 8

    def __init__(self, world, path):
        import torch

        import small_policy

        self.world, self.torch = world, torch
        self.device = os.environ.get("SMALL_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = small_policy.load(os.path.expanduser(path), self.device)
        self.reset()

    def reset(self):
        self.prompt, self.plan = None, collections.deque()

    def action(self, prompt):
        if prompt != self.prompt:
            self.prompt, self.plan = prompt, collections.deque()
        if not self.plan:
            w, torch = self.world, self.torch
            task = self.model.tasks.index(prompt.strip().lower().rstrip("."))
            image, wrist = (torch.as_tensor(w.picture(cam, 256).copy()).permute(2, 0, 1)[None].to(self.device) for cam in ("agentview", "wrist"))
            state = torch.as_tensor(w.state())[None].to(self.device)
            with torch.no_grad(), torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16):
                rows = self.model(image, wrist, state, torch.tensor([task], device=self.device))[0].float().cpu().numpy()
            rows = rows.astype(float)
            rows[:, :6] = rows[:, :6].clip(-1, 1)
            rows[:, 6] = [1.0 if g > 0 else -1.0 for g in rows[:, 6]]
            self.plan.extend(rows[: self.REPLAN])
        return self.plan.popleft()


class ScriptedPolicy:
    """A stand-in for the learned policy, for testing the agent loop: the stage's own program, one action per step.
    With slip > 0 it lets go of what it carries now and then, as a policy that drops things would."""

    def __init__(self, world, slip=0.0, seed=0):
        import queue

        self.world, self.slip, self.rng = world, slip, np.random.default_rng(seed)
        self.queue, self.run = queue, None
        self.reset()

    def reset(self):
        if self.run is not None:
            self.run["alive"] = False
            self.run["go"].put(False)
        self.prompt, self.run = None, None

    def _start(self, prompt):
        import threading

        import plane_programs as pp

        self.reset()
        self.prompt = prompt
        stage = self.world.stage_of(prompt)
        run = self.run = dict(alive=True, go=self.queue.Queue(), out=self.queue.Queue(), n=0,
                              drop=int(self.rng.integers(150, 320)) if self.rng.random() < self.slip else -1)
        policy = self

        class Handed:  # the world, except that a step is handed to whoever asks the policy for an action
            def __getattr__(self, name):
                return getattr(policy.world, name)

            def step(self, action):
                run["n"] += 1
                if 0 <= run["n"] - run["drop"] < 6:
                    action = np.array(action, dtype=float)
                    action[6] = -1.0  # the slip: the gripper opens for a moment
                run["out"].put(np.asarray(action, dtype=float))
                if not run["go"].get() or not run["alive"]:
                    raise SystemExit

        def work():
            if not run["go"].get():
                return
            try:
                if stage:
                    pp.PROGRAMS[stage](pp.DirectMover(Handed()))
            except SystemExit:
                return
            while run["alive"]:  # done, or an unknown sentence: stay still
                run["out"].put(None)
                if not run["go"].get():
                    return

        threading.Thread(target=work, daemon=True).start()

    def action(self, prompt):
        if self.run is None or prompt != self.prompt:
            self._start(prompt)
        self.run["go"].put(True)
        action = self.run["out"].get(timeout=30)
        return action if action is not None else np.array([0, 0, 0, 0, 0, 0, self.world.grip], dtype=float)


def make(world):
    if world.policy_kind.startswith("scripted"):  # "scripted" or "scripted:0.3" (chance of a slip per stage)
        return ScriptedPolicy(world, float(world.policy_kind.partition(":")[2] or 0.0), seed=world.seed or 0)
    if world.policy_kind.startswith("small:"):  # "small:checkpoints/small_v1/policy.pt"
        return SmallPlanePolicy(world, world.policy_kind.partition(":")[2])
    return GrootPlanePolicy(world, world.host, world.port)
