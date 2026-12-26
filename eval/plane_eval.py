"""The toy airplane without an agent: what the policy does when nobody watches it.

    python3 eval/plane_eval.py --mode steps --seeds 5000:5020            # needs ./run_plane.sh running

Modes
  whole     one sentence for the whole assembly ("assemble the toy airplane"), started again until the airplane
            is assembled or the time is up. Nobody tells the policy which step comes next.
  steps     the steps' sentences in order. The simulator's own state says when a step's goal holds, and then the
            next sentence is given; a step gets --seconds at most. No repairs; --retries N gives a failed step
            N more tries from wherever the last one left things.
  skills    every step is tried once by the policy; a step it fails is then done by the scripted program, so that
            the next step can be tried too. Tells which steps the policy can do. Needs the server's --free-programs.
  programs  the scripted programs instead of the policy: a check of the simulator, not a result.
  measured  a fixed script with the senses of the agent in agent_plane_sight and nothing from the simulator: the
            server pauses the policy (the gripper let go, the drill felt a screw go down), the depth camera's
            measurement says whether a step holds, a step that does not hold is given to its program once, and
            at the end the wing is pulled. Server: --no-oracle --drill-signal --free-programs. What the agent
            adds to this is everything the script does not do: stopping early, repairs, a second try.

Results: one line per layout in runs/plane-MODE.jsonl, and a table at the end.
"""
import argparse
import json
import pathlib
import time
import urllib.request

STAGES = [
    ("body", "put the airplane body on the wheel base"),
    ("tail_screw", "put a screw in the tail hole"),
    ("tail_tight", "tighten the tail screw with the drill"),
    ("tail_drill", "put the drill back in its stand"),
    ("wing", "put the top wing on the airplane body"),
    ("wing_screw", "put a screw in the wing hole"),
    ("wing_tight", "tighten the wing screw with the drill"),
    ("wing_drill", "put the drill back in its stand"),
]
WHOLE = "assemble the toy airplane"


class Robot:
    def __init__(self, url):
        self.url = url

    def call(self, method, **args):
        request = urllib.request.Request(self.url, json.dumps({"method": method, "args": args}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as r:
            return json.load(r)

    def score(self):
        with urllib.request.urlopen(self.url + "/eval", timeout=60) as r:
            return json.load(r)

    def run_policy(self, prompt, seconds, done, holds_on=False):
        """Let the policy work on one sentence until done() is true, it has ended, or the time is up.
        holds_on: the step ends with something in the hand (tightening), so there is no letting go to wait for."""
        self.call("wam_act", prompt=prompt, max_seconds=seconds)
        while True:
            report = self.call("watch", seconds=2)
            if done():  # as an attentive supervisor would: let it let go and back off, then stop it
                for _ in range(0 if holds_on else 8):
                    if not any(o["where"] == "held by the gripper" for o in self.call("scene")["objects"].values()):
                        break
                    time.sleep(0.5)
                time.sleep(1.0)
                break
            if report["motion"]["state"] != "running":
                break
        self.call("stop_wam")
        return done()


def one(robot, mode, seed, seconds, retries, tag, tidy=False):
    robot.call("reset", seed=seed, run="%s-%d" % (tag, seed))
    reached, by_policy = [], []
    if mode == "skills":
        for key, prompt in STAGES:
            ok = robot.run_policy(prompt, seconds, lambda: bool(robot.score()["stages"].get(key)), key.endswith("_tight"))
            by_policy.append(bool(ok))
            if not ok:  # the program does it, from wherever the policy left things
                if tidy:  # after screws that fell over and a fallen drill were set right by hand
                    robot.call("tidy")
                answer = robot.call("plane_program", name=key)
                if not robot.score()["stages"].get(key):
                    print("  layout %d, %s: the program did not get there either: %s" % (seed, key, answer.get("note") or answer.get("error")), flush=True)
                    break
            reached.append(key)
    elif mode == "measured":
        def run(prompt):
            robot.call("wam_act", prompt=prompt, max_seconds=seconds)
            while True:
                report = robot.call("watch", seconds=2)
                if report["motion"]["state"] != "running":
                    break
            robot.call("stop_wam")
            return report["motion"].get("reason")

        seen, i = {}, 0
        while i < len(STAGES):
            key, prompt = STAGES[i]
            ended = run(prompt)
            keys = [key]
            if key.endswith("_tight") and ended == "screw driven":  # straight on: the drill goes back from where it is
                run(STAGES[i + 1][1])
                keys.append(STAGES[i + 1][0])
            seen = robot.call("sight")["steps"]
            by_policy += [bool(seen.get(k)) for k in keys]
            for k in keys:
                if not seen.get(k):
                    robot.call("plane_program", name=k)
                    seen = robot.call("sight")["steps"]
            if not all(seen.get(k) for k in keys):
                break  # the program did not get there either, as far as the camera can tell
            reached += keys
            i += len(keys)
        declared = False
        if len(reached) == len(STAGES):
            felt = robot.call("plane_program", name="tug_wing").get("note") or {}
            grams = int("".join(c for c in str(felt.get("felt", "")) if c.isdigit()) or 0) if isinstance(felt, dict) else 0
            declared = grams >= 560
        score = robot.score()
        return dict(seed=seed, mode=mode, success=bool(score["success_now"]), declared=declared, reached=reached, steps_done=len(reached),
                    by_policy=by_policy, sim_seconds=score["sim_seconds"], policy_starts=score.get("policy_starts"), log=score["log"])
    elif mode == "whole":
        start = robot.score()["sim_seconds"]
        while robot.score()["sim_seconds"] - start < 8 * seconds and not robot.score()["success_now"]:
            robot.run_policy(WHOLE, 90, lambda: robot.score()["success_now"])
        reached = [k for k, _ in STAGES if robot.score()["stages"].get(k)]
    else:
        for key, prompt in STAGES:
            ok = False
            for _ in range(1 + retries):
                if mode == "programs":
                    robot.call("plane_program", name=key)
                    ok = bool(robot.score()["stages"].get(key))
                else:
                    ok = robot.run_policy(prompt, seconds, lambda: bool(robot.score()["stages"].get(key)), key.endswith("_tight"))
                if ok:
                    break
            if not ok:
                break
            reached.append(key)
    score = robot.score()
    return dict(seed=seed, mode=mode, success=bool(score["success_now"]), reached=reached, steps_done=len(reached), by_policy=by_policy,
                sim_seconds=score["sim_seconds"], policy_starts=score.get("policy_starts"), log=score["log"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["whole", "steps", "skills", "programs", "measured"], default="steps")
    ap.add_argument("--seeds", default="5000:5010", help="first:last, the last not included")
    ap.add_argument("--seconds", type=float, default=60, help="most seconds of policy for one step")
    ap.add_argument("--retries", type=int, default=0)
    ap.add_argument("--tidy", action="store_true", help="skills mode: fallen screws and a fallen drill are set right by hand before a "
                    "program repairs a step, so that every step gets its try by the policy")
    ap.add_argument("--url", default="http://127.0.0.1:8900")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or "plane-%s%s" % (args.mode, "-retry%d" % args.retries if args.retries else "")
    first, last = (int(v) for v in args.seeds.split(":"))
    robot, rows = Robot(args.url), []
    out = pathlib.Path("runs") / (tag + ".jsonl")
    out.parent.mkdir(exist_ok=True)
    for seed in range(first, last):
        row = one(robot, args.mode, seed, args.seconds, args.retries, tag, args.tidy)
        rows.append(row)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("layout %d: %s, %d of 8 steps, %.0f s" % (seed, "ASSEMBLED" if row["success"] else "not assembled", row["steps_done"], row["sim_seconds"]), flush=True)
    n = len(rows)
    print("\n%s: %d of %d layouts assembled; steps reached on average %.1f of 8" % (tag, sum(r["success"] for r in rows), n, sum(r["steps_done"] for r in rows) / max(n, 1)))
    if args.mode == "measured":
        print("  said done: %d, of which wrongly: %d" % (sum(r["declared"] for r in rows), sum(r["declared"] and not r["success"] for r in rows)))
    for i, (key, _) in enumerate(STAGES):
        if args.mode in ("skills", "measured"):
            tried = [r["by_policy"][i] for r in rows if len(r["by_policy"]) > i]
            print("  step %d %-10s done by the policy in %d of %d tries" % (i + 1, key, sum(tried), len(tried)))
        else:
            print("  step %d %-10s reached in %d of %d" % (i + 1, key, sum(r["steps_done"] > i for r in rows), n))


if __name__ == "__main__":
    main()
