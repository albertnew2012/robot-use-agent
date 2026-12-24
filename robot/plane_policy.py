"""The learned policy for the toy airplane: GR00T N1.7, fine-tuned, behind robot/groot_server.py.

The pictures, the state and the action are laid out as for LIBERO (two 256 pixel pictures, hand position and turn,
two fingers; seven numbers back), so the same server and the same embodiment tag serve both.
The Isaac Python has no msgpack_numpy, so the few lines of it that this needs are here.
"""
import collections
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
        self.world = world
        start = time.time()
        while True:
            try:
                self.conn = websockets.sync.client.connect("ws://%s:%d" % (host, port), max_size=None)
                break
            except OSError as e:
                if time.time() - start > wait:
                    raise RuntimeError("policy server not reachable on port %d: %s" % (port, e))
                time.sleep(1)
        self.reset()

    def reset(self):
        self.prompt, self.plan = None, collections.deque()

    def action(self, prompt):
        if prompt != self.prompt:
            self.prompt, self.plan = prompt, collections.deque()
        if not self.plan:
            w = self.world
            obs = {"observation/image": w.picture("agentview", 256), "observation/wrist_image": w.picture("wrist", 256),
                   "observation/state": w.state(), "prompt": prompt}
            self.conn.send(msgpack.packb(obs, default=_pack, use_bin_type=True))
            answer = msgpack.unpackb(self.conn.recv(timeout=60), object_hook=_unpack, raw=False)
            self.plan.extend(np.asarray(answer["actions"])[: self.REPLAN])
        return self.plan.popleft()


def make(world):
    return GrootPlanePolicy(world, world.host, world.port)
