"""Demonstrations of the toy airplane assembly, made by the programs of robot/plane_programs.py in Isaac Sim.

    OMNI_KIT_ACCEPT_EULA=YES ~/isaaclab-env/bin/python train/record_plane_demos.py --seeds 0:40 --out data/plane/w0 --gpu 0

One episode per stage (six per layout). A stage that the programs do not bring to its goal is not kept, and the
layout ends there. Before about half of the stages the hand first goes somewhere else, unrecorded, so that the
policy also learns to start from wherever an agent left the hand.

One layout in five is recorded under one sentence for the whole assembly instead of a sentence per stage, and
without the still second at the end of a stage: for a policy that has to find the next step by itself.
"""
import argparse
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "robot"))

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="0:10", help="first:last, the last not included")
ap.add_argument("--out", default="data/plane/w0")
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--push", type=float, default=0.04, help="chance per travelling step that the hand is pushed off course")
ap.add_argument("--whole", type=float, default=0.2, help="share of layouts recorded under the sentence for the whole assembly")
args = ap.parse_args()

import numpy as np  # noqa: E402
from plane_world import PlaneWorld  # noqa: E402  (starts Isaac Sim)

import plane_programs as PP  # noqa: E402
from plane_record import Recorder  # noqa: E402

first, last = (int(v) for v in args.seeds.split(":"))
world = PlaneWorld(seed=first, agent_cameras=False, gpu=args.gpu)
rec = Recorder(args.out, seed=first, push=args.push)
log = open(pathlib.Path(args.out) / "log.txt", "a")
for seed in range(first, last):
    world.reset(seed)
    rng = np.random.default_rng(10000 + seed)
    m, start, done = PP.DirectMover(world), time.time(), []
    whole = rng.random() < args.whole
    for key, prompt in PP.STAGES:
        if rng.random() < 0.5:  # start from somewhere else
            m.move([rng.uniform(0.30, 0.60), rng.uniform(-0.25, 0.25), rng.uniform(0.16, 0.36)], rng.uniform(-0.7, 0.7), seconds=6)
        rec.start(PP.WHOLE if whole else prompt, key, seed)
        world.recorder = rec
        try:
            PP.PROGRAMS[key](m)
            if not whole or key == PP.STAGES[-1][0]:
                m.wait(1.0)  # the step is done: staying still is part of what the policy should learn
        except Exception as e:  # noqa: BLE001
            print("  error in", key, repr(e), flush=True)
        world.recorder = None
        ok = PP.stage_done(world, key)
        steps = len(rec.rows["action"])
        rec.stop(keep=ok, steps=steps)
        done.append(ok)
        if not ok:
            break
    line = "seed %d %s stages %s success %s %.0f s" % (seed, "whole" if whole else "steps", "".join("x" if d else "-" for d in done),
                                                      world.success(), time.time() - start)
    print(line, flush=True)
    log.write(line + "\n")
    log.flush()
print("RECORDING DONE", flush=True)
log.close()
os._exit(0)  # Isaac Sim's own shutdown can hang with the processor busy
