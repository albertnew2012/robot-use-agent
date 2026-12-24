"""Demonstrations of the toy airplane assembly, made by the programs of robot/plane_programs.py in Isaac Sim.

    OMNI_KIT_ACCEPT_EULA=YES ~/isaaclab-env/bin/python train/record_plane_demos.py --seeds 0:40 --out data/plane/w0 --gpu 0

One episode per stage (eight per layout). A stage that the programs do not bring to its goal is not kept, and the
layout ends there. Before about two thirds of the stages the hand first does something else, unrecorded: it goes
somewhere else (now and then closing on nothing), or it closes just above the part as after a grasp that missed.
So the policy also learns to start from wherever an agent left the hand, and to try again after a miss.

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

import plane_parts as P  # noqa: E402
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
        kind = rng.random()
        if key.endswith("_drill"):  # the drill is in the hand: now and then to somewhere else with it
            if kind < 0.45:
                m.move([rng.uniform(0.30, 0.60), rng.uniform(-0.25, 0.25), rng.uniform(0.22, 0.36)], rng.uniform(-0.7, 0.7), seconds=6)
        elif kind < 0.45:  # start from somewhere else, now and then with the gripper closed on nothing
            m.move([rng.uniform(0.30, 0.60), rng.uniform(-0.25, 0.25), rng.uniform(0.16, 0.36)], rng.uniform(-0.7, 0.7), seconds=6)
            if rng.random() < 0.35:
                m.gripper(True, 0.4)
        elif kind < 0.65:  # start as after a grasp that missed: closed on nothing just above the part of this step
            part = {"body": "body", "wing": "top_wing"}.get(key) or ("drill" if key.endswith("tight") else PP.free_screw(m))
            pose = m.pose(part)
            at = PP.frame(pose, P.GRASP[part][0]) + np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), 0.065 if part == "drill" else 0.035])
            m.move([at[0], at[1], PP.TRAVEL], rng.uniform(-0.7, 0.7), seconds=6, passing=True)
            m.move(at, seconds=5)
            m.gripper(True, 0.4)
            m.move(at + np.array([0.0, 0.0, rng.uniform(0.0, 0.08)]), seconds=3)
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
