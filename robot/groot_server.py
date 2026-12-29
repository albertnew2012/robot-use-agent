"""GR00T N1.7 for LIBERO behind the same small websocket protocol as openpi-pytorch's pi0.5 server.

Runs with the Isaac-GR00T repo's own environment and code, unchanged:
    ~/Desktop/Isaac-GR00T/.venv/bin/python robot/groot_server.py --port 8000

Observation: observation/image and observation/wrist_image (256 x 256, rotated as in training), observation/state
(x, y, z, axis-angle, two fingers) and prompt. Answer: actions, one row per control step, in LIBERO's own convention.
"""
# This file runs with Isaac-GR00T's own Python. The editor checks with another one, which lacks these packages:
# pyright: reportMissingImports=false
import argparse
import os
import sys
import threading

REPO = os.path.expanduser(os.environ.get("GROOT", "~/Desktop/Isaac-GR00T"))
sys.path.insert(0, REPO)
import msgpack  # noqa: E402
import msgpack_numpy  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import websockets.sync.server  # noqa: E402
from gr00t.data.embodiment_tags import EmbodimentTag  # noqa: E402
from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper  # noqa: E402

PARTS = ("x", "y", "z", "roll", "pitch", "yaw")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(REPO, "checkpoints/GR00T-N1.7-LIBERO/libero_10"))
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--seed", type=int, default=0, help="the same noise for every query, so that failures repeat")
    args = ap.parse_args()
    policy = Gr00tSimPolicyWrapper(Gr00tPolicy(
        embodiment_tag=EmbodimentTag.resolve("LIBERO_PANDA"), model_path=args.model, device="cuda", strict=True))
    language = policy.get_modality_config()["language"].modality_keys[0]

    one_at_a_time = threading.Lock()  # the model keeps state while it answers, and mixes up parallel questions

    def infer(obs):
        state = np.asarray(obs["observation/state"], dtype=np.float32).ravel()
        flat = {"video.image": np.asarray(obs["observation/image"], dtype=np.uint8)[None, None],
                "video.wrist_image": np.asarray(obs["observation/wrist_image"], dtype=np.uint8)[None, None],
                "state.gripper": state[None, None, 6:8], language: [str(obs["prompt"])]}
        flat.update({"state." + p: state[None, None, i:i + 1] for i, p in enumerate(PARTS)})
        with one_at_a_time:
            torch.manual_seed(args.seed)
            action, _ = policy.get_action(flat)
        rows = np.concatenate([np.asarray(action["action." + p])[0] for p in PARTS + ("gripper",)], axis=-1).astype(np.float64)
        rows[:, 6] = -np.sign(2 * rows[:, 6] - 1)  # GR00T: 1 is open; LIBERO: -1 is open
        return rows

    def handler(conn):
        for message in conn:
            obs = msgpack.unpackb(message, object_hook=msgpack_numpy.decode, raw=False)
            conn.send(msgpack.packb({"actions": infer(obs)}, default=msgpack_numpy.encode, use_bin_type=True))

    print("groot server on ws://%s:%d, language key %s" % (args.host, args.port, language), flush=True)
    with websockets.sync.server.serve(handler, args.host, args.port, max_size=None) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
