"""Trains the small policy (robot/small_policy.py) on recordings of the airplane assembly.

    CUDA_VISIBLE_DEVICES=1 ~/isaaclab-env/bin/python train/train_small.py data/plane2/w* --out checkpoints/small_v1

Takes the folders that train/record_plane_demos.py and train/record_plane_fixes.py write. The videos are read
once and kept as single JPEG pictures (in --cache, about 15 kB per step for both cameras), which the loader's
workers decode as they are asked for. A sample is one step of one episode: the two pictures and the state at
that step, and the HORIZON actions that follow it. Steps in which nothing happens (waiting for the gripper
command to be given, the still second at the end of a stage) are left out unless --pauses is given; with
--pauses, the actions after the end of an episode that ended at rest count as "stay at rest".

Layouts whose seed ends in 19, 39, 59, ... are held back, and now and then the policy's actions are compared
with the recorded ones on them: that number (mean difference per action number) is printed as "held back".
"""
import argparse
import copy
import json
import math
import multiprocessing
import os
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "robot"))
from plane_record import BACK, after_repairs, drill_way_back, late_start, pausing  # noqa: E402


def cache_episode(job):
    """One episode's two videos as JPEG pictures in one file."""
    import cv2
    import imageio

    raw, out = job
    if os.path.exists(out):
        return
    cv2.setNumThreads(1)
    d = {}
    for cam in ("image", "wrist"):
        bufs = [cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1] for f in imageio.get_reader(raw[:-4] + "_%s.mp4" % cam)]
        d[cam], d[cam + "_at"] = np.concatenate(bufs), np.cumsum([0] + [len(b) for b in bufs])
    np.savez(out + ".tmp.npz", **d)
    os.replace(out + ".tmp.npz", out)


def read(folders, cache, pauses, early="fix"):
    """All episodes of the folders: states, actions, the sentence, and the pictures as JPEG bytes."""
    jobs = []
    for folder in folders:
        folder = pathlib.Path(folder)
        for raw in sorted((folder / "raw").glob("*.npz")):
            jobs.append((str(raw), str(pathlib.Path(cache) / ("%s_%s_%s.npz" % (folder.parent.name, folder.name, raw.stem)))))
    os.makedirs(cache, exist_ok=True)
    todo = [j for j in jobs if not os.path.exists(j[1])]
    if todo:
        print("reading %d videos into %s ..." % (2 * len(todo), cache), flush=True)
        with multiprocessing.Pool(10) as pool:
            pool.map(cache_episode, todo, chunksize=4)
    episodes, dropped, late, halved = [], 0, 0, 0
    for raw, out in jobs:
        d, pics = np.load(raw), np.load(out)
        meta = json.loads(str(d["meta"]))
        e = dict(state=d["state"].astype(np.float32), action=d["action"].astype(np.float32), task=meta["task"], seed=meta["seed"], raw=raw,
                 key=meta.get("key"))
        n = len(e["action"])
        if len(pics["image_at"]) - 1 != n or len(pics["wrist_at"]) - 1 != n:
            print("skipped (pictures and actions differ in number):", raw)
            continue
        keep = np.ones(n, bool) if pauses else ~pausing(e["state"], e["action"])
        first = after_repairs(e["state"], e["action"]) if early in raw else late_start(e["state"], e["action"])
        keep[:first] = False  # see those two functions in robot/plane_record.py
        late += first > 0
        dropped += n - int(keep.sum())
        # Tightening and putting the drill back were one step in the first recordings: such an episode becomes two.
        cut = drill_way_back(e["state"], e["action"]) if str(e["key"]).endswith("_tight") else n
        for a, b, back in ((0, cut, False), (cut, n, True)):
            part = keep & (np.arange(n) >= a) & (np.arange(n) < b)
            if part.sum() < 8:
                continue
            piece = dict(e, state=e["state"][part], action=e["action"][part])
            if back:
                piece.update(task=BACK, key=e["key"].replace("_tight", "_drill"))
                halved += 1
            for cam in ("image", "wrist"):
                at = pics[cam + "_at"]
                piece[cam], piece[cam + "_lo"], piece[cam + "_hi"] = pics[cam], at[:-1][part], at[1:][part]
            piece["rest"] = bool(pauses and np.abs(piece["action"][-10:, :6]).max() < 1e-6)  # ended with the hand at rest
            episodes.append(piece)
    print("%d episodes of the old step 'tighten and put the drill back' gave a second episode, '%s'" % (halved, BACK), flush=True)
    print("steps left out: %d (pauses%s); %d episodes begin later (after a rise or a repair that is no longer recorded)" % (
        dropped, " kept" if pauses else "", late), flush=True)
    return episodes


def whole_sentence(episodes):
    """The one sentence that is used for every step: the sentence for the whole assembly."""
    steps = {}
    for e in episodes:
        steps.setdefault(e["task"], set()).add(e["key"])
    most = max(steps, key=lambda t: len(steps[t]))  # ("put the drill back" serves two steps, this one all of them)
    return most if len(steps[most]) > 2 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="data/cache_small")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--shift", type=int, default=6, help="pictures are shifted by up to this many pixels, each camera by itself")
    ap.add_argument("--pauses", action="store_true", help="keep the steps in which nothing happens (they are left out otherwise)")
    ap.add_argument("--boost", type=float, default=1.0, help="how many times as often steps of the --boost-match folders are drawn")
    ap.add_argument("--boost-match", default="fix", help="folders whose path contains this are the boosted ones")
    ap.add_argument("--whole", action="store_true", help="keep the sentence for the whole assembly on the episodes recorded under it")
    ap.add_argument("--init", default=None, help="a saved policy to go on from (with more data, say)")
    ap.add_argument("--save-every", type=int, default=5000)
    args = ap.parse_args()

    import cv2
    import torch

    import small_policy

    episodes = read(args.folders, args.cache, args.pauses, args.boost_match)
    tasks = sorted({e["task"] for e in episodes})  # the list stays as it is, also when a sentence loses its episodes
    if not args.whole:
        # One layout in five was recorded under one sentence for the whole assembly. To follow that sentence the
        # policy has to read from the scene which step is due, and it then does so under the other sentences too:
        # told to tighten a screw it has been seen to fetch the wing. So those episodes get their step's sentence.
        whole, named, changed = whole_sentence(episodes), {}, 0
        for e in episodes:
            if e["task"] != whole:
                named.setdefault(e["key"], e["task"])
        for e in episodes:
            if e["task"] == whole and e["key"] in named:
                e["task"], changed = named[e["key"]], changed + 1
        print("%d episodes recorded under the sentence for the whole assembly now carry their step's sentence" % changed, flush=True)
    held = [e for e in episodes if e["seed"] % 20 == 19]
    train = [e for e in episodes if e["seed"] % 20 != 19]
    print("%d episodes to learn from (%d steps), %d held back; %d sentences" % (
        len(train), sum(len(e["action"]) for e in train), len(held), len(tasks)), flush=True)

    class Steps(torch.utils.data.Dataset):
        def __init__(self, episodes, shift):
            self.episodes, self.shift = episodes, shift
            self.ends = np.cumsum([len(e["action"]) for e in episodes])

        def __len__(self):
            return int(self.ends[-1])

        def __getitem__(self, i):
            k = int(np.searchsorted(self.ends, i, side="right"))
            e, t = self.episodes[k], int(i - (self.ends[k - 1] if k else 0))
            pics = []
            for cam in ("image", "wrist"):
                img = cv2.imdecode(e[cam][e[cam + "_lo"][t]:e[cam + "_hi"][t]], cv2.IMREAD_COLOR)[..., ::-1]
                if self.shift:
                    s, (dy, dx) = self.shift, np.random.randint(0, 2 * self.shift + 1, 2)
                    img = np.pad(img, ((s, s), (s, s), (0, 0)), mode="edge")[dy:dy + 256, dx:dx + 256]
                pics.append(np.ascontiguousarray(img.transpose(2, 0, 1)))
            h, n = args.horizon, len(e["action"])
            action, counts = np.zeros((h, 7), np.float32), np.zeros(h, np.float32)
            m = min(h, n - t)
            action[:m], counts[:m] = e["action"][t:t + m], 1.0
            if m < h:
                action[m:, 6] = action[m - 1, 6]  # the gripper stays as it is
                counts[m:] = 1.0 if e["rest"] else 0.0
            return pics[0], pics[1], e["state"][t], tasks.index(e["task"]), action, counts

    def start_worker(_):
        cv2.setNumThreads(0)

    data = Steps(train, args.shift)
    if args.boost != 1.0:
        weights = np.concatenate([np.full(len(e["action"]), args.boost if args.boost_match in e["raw"] else 1.0) for e in train])
        print("boosted steps: %d of %d, drawn %.1f times as often" % ((weights != 1.0).sum(), len(weights), args.boost), flush=True)
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(weights), num_samples=args.steps * args.batch, replacement=True)
    else:
        sampler = torch.utils.data.RandomSampler(data, replacement=True, num_samples=args.steps * args.batch)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch, sampler=sampler, num_workers=args.workers, pin_memory=True,
                                         drop_last=True, worker_init_fn=start_worker, persistent_workers=True, prefetch_factor=4)
    check = Steps(held, 0) if held else None
    check_at = np.random.default_rng(0).choice(len(check), min(len(check), 2048), replace=False) if held else []

    dev = "cuda"
    model = small_policy.SmallPolicy(tasks, horizon=args.horizon, pretrained=True)
    if args.init:
        saved = torch.load(args.init, map_location="cpu", weights_only=False)
        weights, before = dict(saved["model"]), saved["config"]["tasks"]
        if before != tasks:  # a sentence more than then: each sentence keeps its vector, a new one starts from the tightening ones
            near = [i for i, t in enumerate(before) if "tighten" in t] or list(range(len(before)))
            for name in ("task.weight", "task_query.weight"):
                if name in weights:
                    weights[name] = torch.stack([weights[name][before.index(t)] if t in before else weights[name][near].mean(0) for t in tasks])
            print("sentences of --init: %d, now: %d" % (len(before), len(tasks)), flush=True)
        small_policy.fill(model, weights)
    else:
        states = np.concatenate([e["state"] for e in train])
        model.state_mean.copy_(torch.tensor(states.mean(0)))
        model.state_std.copy_(torch.tensor(states.std(0) + 1e-3))
    model.to(dev)
    average = copy.deepcopy(model).eval()  # a running average of the weights: this is what gets saved and used
    for p in average.parameters():
        p.requires_grad_(False)
    slow = [p for n, p in model.named_parameters() if n.startswith("trunks.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("trunks.")]
    opt = torch.optim.AdamW([{"params": slow, "lr": args.lr * 0.3}, {"params": rest, "lr": args.lr}], weight_decay=1e-4)
    warm = 500
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))))

    def held_back():
        errs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for a in range(0, len(check_at), 128):
                rows = [check[int(i)] for i in check_at[a:a + 128]]
                image, wrist, state, task, action, counts = (torch.as_tensor(np.stack([r[j] for r in rows])).to(dev) for j in range(6))
                diff = (average(image, wrist, state, task).float() - action).abs() * counts[..., None]
                errs.append((diff.sum((0, 1)) / counts.sum()).cpu().numpy())
        return np.mean(errs, 0)

    def save(step, val):
        os.makedirs(args.out, exist_ok=True)
        torch.save({"model": average.state_dict(), "config": model.config, "step": step, "held_back": None if val is None else val.tolist(),
                    "folders": args.folders}, os.path.join(args.out, "policy.pt"))

    print("training: %d steps of %d samples" % (args.steps, args.batch), flush=True)
    start, losses = time.time(), []
    for step, batch in enumerate(loader, 1):
        image, wrist, state, task, action, counts = (b.to(dev, non_blocking=True) for b in batch)
        with torch.no_grad():  # brightness and contrast, per picture
            both = []
            for x in (image, wrist):
                x = x.float()
                gain, light = (torch.empty(len(x), 1, 1, 1, device=dev).uniform_(0.85, 1.15) for _ in range(2))
                mean = x.mean((1, 2, 3), keepdim=True)
                both.append((((x - mean) * gain + mean) * light).clamp_(0, 255))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(both[0], both[1], state, task)
        loss = ((pred.float() - action).abs() * counts[..., None]).sum() / (counts.sum() * 7)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()
        with torch.no_grad():
            keep = min(0.999, (1 + step) / (10 + step))
            for a, p in zip(average.parameters(), model.parameters()):
                a.lerp_(p, 1 - keep)
        losses.append(float(loss))
        if step % 200 == 0:
            print("step %6d  loss %.4f  %.1f steps/s  lr %.1e" % (step, np.mean(losses), step / (time.time() - start), plan.get_last_lr()[1]), flush=True)
            losses = []
        if step % args.save_every == 0 or step == args.steps:
            val = held_back() if held else None
            save(step, val)
            if val is not None:
                print("step %6d  held back: %s  mean %.4f" % (step, np.round(val, 3), val.mean()), flush=True)
    print("TRAINING DONE", flush=True)


if __name__ == "__main__":
    main()
