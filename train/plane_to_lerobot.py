"""Turns the recordings of train/record_plane_demos.py into the dataset layout that GR00T N1.7 trains on.

    ~/Desktop/Isaac-GR00T/.venv/bin/python train/plane_to_lerobot.py data/plane/w* --out data/plane_lerobot

The layout is that of the LIBERO datasets GR00T was fine-tuned on (LeRobot v2.1): one parquet file and two videos
per episode, the state as hand position, hand turn (axis-angle) and two finger positions, the action as seven
numbers with the gripper as 1 = open, 0 = closed. Videos are linked, not copied.

With --no-pauses the steps in which nothing happens are left out (see pausing() in robot/plane_record.py), as in
the "no_noops" LIBERO data, together with what train/train_small.py leaves out of the first recordings (a rise
right above the part, repairs inside takeover episodes), and the videos are written anew without those frames.
Episodes recorded when tightening and putting the drill back were one step are divided into the two steps.
"""
import argparse
import json
import multiprocessing
import os
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "robot"))
from plane_record import BACK, after_repairs, drill_way_back, late_start, pausing  # noqa: E402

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


def cut_video(job):
    """A video without the frames that are not kept."""
    import av

    src, dst, keep = job
    with av.open(src) as cin, av.open(dst, "w") as cout:
        stream = cout.add_stream("libx264", rate=20)
        stream.pix_fmt, stream.options = "yuv420p", {"crf": "17"}
        for i, frame in enumerate(cin.decode(video=0)):
            if i == 0:
                stream.width, stream.height = frame.width, frame.height
            if keep[i]:
                for packet in stream.encode(av.VideoFrame.from_ndarray(frame.to_ndarray(format="rgb24"), format="rgb24")):
                    cout.mux(packet)
        for packet in stream.encode():
            cout.mux(packet)


def video_feature(size):
    return {"dtype": "video", "shape": [size, size, 3], "names": ["height", "width", "rgb"],
            "info": {"video.height": size, "video.width": size, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "video.fps": 20, "video.channels": 3, "has_audio": False}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--no-pauses", action="store_true", help="leave out the steps in which nothing happens")
    ap.add_argument("--whole", action="store_true", help="keep the sentence for the whole assembly on the episodes recorded under it")
    ap.add_argument("--early", default="fix", help="folders whose path does not contain this were recorded with the first programs")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    tasks, episodes, index, cuts = {}, [], 0, []
    raws = [raw for folder in args.folders for raw in sorted(pathlib.Path(folder, "raw").glob("*.npz"))]
    metas = [json.loads(str(np.load(raw)["meta"])) for raw in raws]
    # The sentence of each step, and the one sentence that was used for every step (see train/train_small.py for
    # why episodes recorded under that one get their step's sentence unless --whole is given).
    steps = {}
    for m in metas:
        steps.setdefault(m["task"], set()).add(m["key"])
    whole = max(steps, key=lambda t: len(steps[t]))
    whole = whole if len(steps[whole]) > 2 else None  # ("put the drill back" serves two steps, this one all of them)
    named = {m["key"]: m["task"] for m in metas if m["task"] != whole}
    for t in sorted(set(steps) | {BACK}):  # the same numbers for the sentences whatever the order of the folders
        tasks.setdefault(t, len(tasks))
    for raw, meta in zip(raws, metas):
        d = np.load(raw)
        n_all = len(d["action"])
        if not args.whole and meta["task"] == whole and meta["key"] in named:
            meta["task"] = named[meta["key"]]
        keep = ~pausing(d["state"], d["action"]) if args.no_pauses else np.ones(n_all, bool)
        if args.no_pauses:  # see late_start() and after_repairs() in robot/plane_record.py
            keep[:(after_repairs if args.early in str(raw) else late_start)(d["state"], d["action"])] = False
        # Tightening and putting the drill back were one step in the first recordings: such an episode becomes two.
        cut = drill_way_back(d["state"], d["action"]) if str(meta["key"]).endswith("_tight") else n_all
        for lo, hi, back in ((0, cut, False), (cut, n_all, True)):
            part = keep & (np.arange(n_all) >= lo) & (np.arange(n_all) < hi)
            if part.sum() < 8:
                continue
            sentence = BACK if back else meta["task"]
            task, ep = tasks.setdefault(sentence, len(tasks)), len(episodes)
            n, state = int(part.sum()), steady_turn(d["state"])[part]
            action = d["action"].astype(np.float32)[part]
            action[:, 6] = (action[:, 6] < 0).astype(np.float32)  # ours: -1 open, +1 closed
            pd.DataFrame({
                "observation.state": list(state), "action": list(action),
                "timestamp": (np.arange(n) / 20).astype(np.float32), "frame_index": np.arange(n), "episode_index": ep,
                "index": np.arange(index, index + n), "task_index": task,
            }).to_parquet(out / "data/chunk-000" / ("episode_%06d.parquet" % ep))
            for cam, key in (("image", "observation.images.image"), ("wrist", "observation.images.wrist_image")):
                target = out / "videos/chunk-000" / key / ("episode_%06d.mp4" % ep)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_symlink() or target.exists():
                    target.unlink()
                if part.all():
                    os.symlink(raw.with_name(raw.stem + "_%s.mp4" % cam).resolve(), target)
                else:
                    cuts.append((str(raw.with_name(raw.stem + "_%s.mp4" % cam)), str(target), part))
            episodes.append({"episode_index": ep, "tasks": [sentence], "length": n})
            index += n
    if cuts:
        with multiprocessing.Pool(8) as pool:
            pool.map(cut_video, cuts, chunksize=4)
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
