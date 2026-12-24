"""Turns the recordings of train/record_plane_demos.py into the dataset layout that GR00T N1.7 trains on.

    ~/Desktop/Isaac-GR00T/.venv/bin/python train/plane_to_lerobot.py data/plane/w* --out data/plane_lerobot

The layout is that of the LIBERO datasets GR00T was fine-tuned on (LeRobot v2.1): one parquet file and two videos
per episode, the state as hand position, hand turn (axis-angle) and two finger positions, the action as seven
numbers with the gripper as 1 = open, 0 = closed. Videos are linked, not copied.
"""
import argparse
import json
import os
import pathlib

import numpy as np
import pandas as pd

MODALITY = {
    "state": {k: {"start": i, "end": i + 1} for i, k in enumerate(["x", "y", "z", "roll", "pitch", "yaw"])},
    "action": {k: {"start": i, "end": i + 1} for i, k in enumerate(["x", "y", "z", "roll", "pitch", "yaw", "gripper"])},
    "video": {"image": {"original_key": "observation.images.image"}, "wrist_image": {"original_key": "observation.images.wrist_image"}},
    "annotation": {"human.action.task_description": {"original_key": "task_index"}},
}
MODALITY["state"]["gripper"] = {"start": 6, "end": 8}


def steady_turn(state):
    """The hand's turn in the form of robot/plane_world.py's state_turn. Recordings made before that existed have
    it in a form that jumps between two signs; for rows that are already steady this changes nothing."""
    v = state[:, 3:6].astype(np.float64)
    angle = np.linalg.norm(v, axis=1, keepdims=True)
    axis = v / np.maximum(angle, 1e-9)
    q = np.concatenate([np.cos(angle / 2), axis * np.sin(angle / 2)], axis=1)
    q = np.where(q[:, 1:2] >= 0, q, -q)
    turn = q[:, 1:] / np.sqrt(np.maximum(1.0 - q[:, :1] ** 2, 1e-12)) * 2 * np.arccos(np.clip(q[:, :1], -1, 1))
    out = state.astype(np.float32).copy()
    out[:, 3:6] = turn
    return out


def video_feature(size):
    return {"dtype": "video", "shape": [size, size, 3], "names": ["height", "width", "rgb"],
            "info": {"video.height": size, "video.width": size, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "video.fps": 20, "video.channels": 3, "has_audio": False}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    tasks, episodes, index = {}, [], 0
    for folder in args.folders:
        for raw in sorted(pathlib.Path(folder, "raw").glob("*.npz")):
            d = np.load(raw)
            meta = json.loads(str(d["meta"]))
            task = tasks.setdefault(meta["task"], len(tasks))
            n, ep = len(d["action"]), len(episodes)
            action = d["action"].astype(np.float32).copy()
            action[:, 6] = (action[:, 6] < 0).astype(np.float32)  # ours: -1 open, +1 closed
            pd.DataFrame({
                "observation.state": list(steady_turn(d["state"])), "action": list(action),
                "timestamp": (np.arange(n) / 20).astype(np.float32), "frame_index": np.arange(n), "episode_index": ep,
                "index": np.arange(index, index + n), "task_index": task,
            }).to_parquet(out / "data/chunk-000" / ("episode_%06d.parquet" % ep))
            for cam, key in (("image", "observation.images.image"), ("wrist", "observation.images.wrist_image")):
                target = out / "videos/chunk-000" / key / ("episode_%06d.mp4" % ep)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_symlink() or target.exists():
                    target.unlink()
                os.symlink(raw.with_name(raw.stem + "_%s.mp4" % cam).resolve(), target)
            episodes.append({"episode_index": ep, "tasks": [meta["task"]], "length": n})
            index += n
    with open(out / "meta/episodes.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in episodes)
    with open(out / "meta/tasks.jsonl", "w") as f:
        f.writelines(json.dumps({"task_index": i, "task": t}) + "\n" for t, i in tasks.items())
    json.dump(MODALITY, open(out / "meta/modality.json", "w"), indent=4)
    names = ["x", "y", "z", "axis_angle1", "axis_angle2", "axis_angle3", "gripper"]
    scalar = lambda t: {"dtype": t, "shape": [1], "names": None}  # noqa: E731
    json.dump({
        "codebase_version": "v2.1", "robot_type": "franka", "total_episodes": len(episodes), "total_frames": index,
        "total_tasks": len(tasks), "total_videos": 2 * len(episodes), "total_chunks": 1, "chunks_size": 100000, "fps": 20,
        "splits": {"train": "0:%d" % len(episodes)},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.images.image": video_feature(args.size), "observation.images.wrist_image": video_feature(args.size),
            "observation.state": {"dtype": "float32", "shape": [8], "names": {"motors": names + ["gripper"]}},
            "action": {"dtype": "float32", "shape": [7], "names": {"motors": names}},
            "timestamp": scalar("float32"), "frame_index": scalar("int64"), "episode_index": scalar("int64"),
            "index": scalar("int64"), "task_index": scalar("int64"),
        },
    }, open(out / "meta/info.json", "w"), indent=4)
    print("%d episodes, %d frames, %d tasks -> %s" % (len(episodes), index, len(tasks), out))


if __name__ == "__main__":
    main()
