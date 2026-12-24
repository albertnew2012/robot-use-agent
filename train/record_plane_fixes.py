"""Demonstrations of getting a step right after the policy got it wrong (the DAgger idea, with programs as expert).

    OMNI_KIT_ACCEPT_EULA=YES ~/isaaclab-env/bin/python train/record_plane_fixes.py --seeds 3000:3040 --out data/plane_fix/w3000

Needs robot/groot_server.py running with the policy to be corrected (--policy-port). For every step of a layout the
policy is given the step's sentence and works, unrecorded, until one of these: the step's goal holds; it has stopped
moving; its time is up; or, now and then, a moment picked at random. If the goal does not hold, the programs
take over from where the policy left the hand and the parts: first, unrecorded, whatever has to be set right
(tidy() by hand, make_ready() by program), then the step itself (do_step()), which is recorded as an episode for
the same sentence. So the dataset gains the starts the policy really gets into, with the way to the goal from them.

The log tells how often the policy did a step by itself: a free test of it on layouts it has not seen.
"""
import argparse
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "robot"))

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="3000:3010", help="first:last, the last not included")
ap.add_argument("--out", default="data/plane_fix/w3000")
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--policy-port", type=int, default=8000)
ap.add_argument("--policy", default="groot", help="groot, or scripted:0.5 to test this script without a trained policy")
ap.add_argument("--push", type=float, default=0.04, help="chance per travelling step that the hand is pushed off course")
ap.add_argument("--seconds", type=float, default=45.0, help="the longest the policy may work on one step")
ap.add_argument("--only", default="", help="steps the policy tries, e.g. tail_tight,tail_drill,wing_tight,wing_drill; the others are "
                "done by program")
ap.add_argument("--early", type=float, default=0.3, help="share of steps where the policy is cut off at a random moment")
args = ap.parse_args()

import numpy as np  # noqa: E402
from plane_world import PlaneWorld  # noqa: E402  (starts Isaac Sim)

import plane_parts as P  # noqa: E402
import plane_programs as PP  # noqa: E402
from plane_record import Recorder  # noqa: E402

first, last = (int(v) for v in args.seeds.split(":"))
only = [k for k in args.only.split(",") if k]
world = PlaneWorld(seed=first, policy=args.policy, port=args.policy_port, agent_cameras=False, gpu=args.gpu)
policy = world.make_policy()
rec = Recorder(args.out, seed=first, push=args.push)
log = open(pathlib.Path(args.out) / "log.txt", "a")


def policy_tries(key, prompt, rng):
    """Lets the policy work on a step. Returns why it ended: done, still, early or time."""
    policy.reset()
    limit = int(args.seconds * world.hz)
    cut = int(rng.uniform(2.0, 25.0) * world.hz) if rng.random() < args.early else limit
    trail = []
    for n in range(limit):
        world.step(np.asarray(policy.action(prompt), dtype=float))
        if n % 10 == 9:
            if PP.stage_done(world, key):
                for i in range(100):  # until it has let go and backed off, as when a supervisor stops it
                    world.step(np.asarray(policy.action(prompt), dtype=float))
                    if i >= 20 and (key.endswith("_tight") or (world.held() is None and world.grip < 0)):
                        break  # (after tightening the drill stays in the hand: a second, and it is stopped)
                return "done"
            trail.append(np.append(world._tcp()[0], world.observe()["gripper_width"]))
            if len(trail) > 8 and np.abs(trail[-1] - trail[-9]).max() < 0.004:  # nothing has moved for four seconds
                return "still"
        if n >= cut:
            return "early"
    return "time"


def tidy(m):
    """What a person at the table would set right by hand before the demonstration goes on: screws that lean or
    lie go back upright into free holes of the rack, and a drill that fell goes back into its stand. The policy is
    not meant to learn these repairs (an agent has programs for them), so they are done at once and not recorded."""
    if not world.untidy():
        return
    hand, _ = m.hand()
    if hand[2] < PP.TRAVEL - 0.03:  # out of the way first
        m.gripper(False, 0.3)
        m.move([hand[0], hand[1], PP.TRAVEL], seconds=5, passing=True)
    things = world.tidy()
    m.wait(0.5)
    print("  tidied by hand: %s" % ", ".join(things), flush=True)


for seed in range(first, last):
    world.reset(seed)
    rng = np.random.default_rng(20000 + seed)
    m, start, marks = PP.DirectMover(world), time.time(), []
    for key, prompt in PP.STAGES:
        if only and key not in only:  # not what this run is after: done by program, unrecorded
            PP.finish(m, key)
            if not PP.stage_done(world, key):
                break
            marks.append(".")
            continue
        why = policy_tries(key, prompt, rng)
        if PP.stage_done(world, key):
            marks.append("P")  # the policy did it
            continue
        m.grip, m.yaw = world.grip, PP.hand_yaw(m)  # the mover goes on from the hand as the policy left it
        # Not recorded: what a person would set right by hand (tidy), and what the programs set right before the
        # step can be done in the ordinary way (a part laid flat, a screw taken out of the way: make_ready). Those
        # are an agent's repairs. Recorded under the step's sentence they taught the policy to carry a body away
        # from the wheel base. Recorded: the step itself, from wherever the hand then is (do_step).
        held = problem = None
        try:
            here, _ = m.hand()
            if not (0.20 < here[0] < 0.66 and abs(here[1]) < 0.36 and here[2] < 0.42):
                # The policy left the arm stretched out at the table's edge: back to the starting posture, joint
                # by joint, as the robot server does before a program (straight-line moves go astray from there).
                goal = np.asarray(world.start_joints, dtype=float)
                for _ in range(300):
                    now = np.asarray(world.joints(), dtype=float)
                    if np.abs(goal - now).max() < 0.02:
                        break
                    world.step_joints(now + np.clip(goal - now, -0.05, 0.05))
                m.yaw = PP.hand_yaw(m)
            tidy(m)
            held, problem = PP.make_ready(m, key)
        except Exception as e:  # noqa: BLE001
            problem = repr(e)
        rec.start(prompt, key, seed)
        world.recorder = rec
        try:
            if not problem:
                problem = PP.do_step(m, key, held)
                m.wait(1.0)
        except Exception as e:  # noqa: BLE001
            problem = repr(e)
        world.recorder = None
        ok = PP.stage_done(world, key)
        rec.stop(keep=ok, steps=len(rec.rows["action"]), after=why)
        marks.append({"still": "s", "early": "e", "time": "t", "done": "d"}[why] if ok else "-")
        if not ok:
            print("  seed %d %s: not repaired after %s (%s)" % (seed, key, why, problem), flush=True)
            break
    line = "seed %d steps %s success %s %.0f s" % (seed, "".join(marks), world.success(), time.time() - start)
    print(line, flush=True)
    log.write(line + "\n")
    log.flush()
print("RECORDING DONE", flush=True)
log.close()
os._exit(0)  # Isaac Sim's own shutdown can hang with the processor busy
