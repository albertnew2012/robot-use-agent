"""Was the agent right each time it decided that a step was done, or not done?

    python3 eval/plane_verdicts.py "runs/pict-51*.frames" "runs/sight-51*.frames"

Works from what the server wrote during a run (events.jsonl: the agent's calls; trace.jsonl: where every part was,
every quarter second), so it needs no simulator and suits runs in which the agent was not told the scene.

The agent's decisions are read off what it starts:
  the same step again            it judged the last try a failure
  a later step                   it judged every step up to there done
and each is held against the parts' true places at that moment, with the simulator's own conditions for a step.
"""
import glob
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "robot"))
import plane_parts as P  # noqa: E402

STEPS = ["body", "tail_screw", "tail_tight", "tail_drill", "wing", "wing_screw", "wing_tight", "wing_drill"]
SENTENCES = {"put the airplane body on the wheel base": ["body"], "put a screw in the tail hole": ["tail_screw"],
             "tighten the tail screw with the drill": ["tail_tight"], "put the drill back in its stand": ["tail_drill", "wing_drill"],
             "put the top wing on the airplane body": ["wing"], "put a screw in the wing hole": ["wing_screw"],
             "tighten the wing screw with the drill": ["wing_tight"]}


def rel(parts, child, parent):
    """A part's place in another's frame: x, y, z and turn, from the trace's x, y, z, yaw."""
    c, p = np.array(parts[child]), np.array(parts[parent])
    d, a = c[:3] - p[:3], -p[3]
    turn = (c[3] - p[3] + math.pi) % (2 * math.pi) - math.pi
    return np.array([d[0] * math.cos(a) - d[1] * math.sin(a), d[0] * math.sin(a) + d[1] * math.cos(a), d[2], turn])


def truth(parts, held, memory):
    """Which steps hold, by the conditions of plane_world.py (a screw's lean is not in the trace and is left out)."""
    b = rel(parts, "body", "wheel_base")
    body = abs(b[0] - P.BODY_ON_BASE[0]) < 0.006 and abs(b[1]) < 0.006 and abs(b[2] - P.BODY_ON_BASE[2]) < 0.004 and abs(b[3]) < math.radians(6)
    w = rel(parts, "top_wing", "body")
    wing = abs(w[0] - P.WING_ON_BODY[0]) < 0.006 and abs(w[1]) < 0.008 and abs(w[2] - P.WING_ON_BODY[2]) < 0.004 and abs(w[3]) < math.radians(8)
    state = {}
    for hole, (x, y) in P.HOLES.items():
        top = P.BODY_TOP + (P.WING_THICK if hole == "wing" and wing else 0.0)
        ups = []
        for s in P.SCREWS:
            r = rel(parts, s, "body")
            up = r[2] - (top - P.SCREW_SHAFT - P.SCREW_SINK)
            if abs(r[0] - x) < 0.004 and abs(r[1] - y) < 0.004 and -0.003 < up < 0.016:
                ups.append(up)
        state[hole] = (bool(ups), bool(ups) and min(ups) < 0.006)  # a driven screw is down by 10 mm; some stop 3 mm short
    d = rel(parts, "drill", "drill_stand")
    home = math.hypot(d[0], d[1]) < 0.012 and abs(d[2] - (P.STAND_TOP - P.DRILL_BIT)) < 0.006 and held != "drill"
    memory["back"] = memory.get("back", False) or (home and state["tail"][1])
    return dict(body=bool(body), tail_screw=state["tail"][0], tail_tight=state["tail"][1], tail_drill=bool(memory["back"] and state["tail"][1]),
                wing=bool(wing), wing_screw=state["wing"][0], wing_tight=state["wing"][1], wing_drill=bool(state["wing"][1] and home))


def one(folder):
    folder = pathlib.Path(folder)
    events = [json.loads(l) for l in open(folder / "events.jsonl")]
    trace = [json.loads(l) for l in open(folder / "trace.jsonl")]
    memory, at, i = {}, {}, 0
    starts = [e for e in events if e.get("call") == "wam_act"]
    now = truth(trace[0]["parts"], trace[0].get("held"), memory)
    for e in starts:  # the truth at each start, walking the trace once so that "the drill was back" is remembered
        while i < len(trace) and trace[i]["step"] <= e["step"]:
            now = truth(trace[i]["parts"], trace[i].get("held"), memory)
            i += 1
        at[e["step"]] = dict(now)
    out, last = [], None
    for e in starts:
        keys = SENTENCES.get(e["args"]["prompt"].strip().lower().rstrip("."))
        if not keys:
            continue
        now = at[e["step"]]
        key = keys[0] if len(keys) == 1 else ("tail_drill" if last is None or STEPS.index(last) < 4 else "wing_drill")
        if last is not None:
            if key == last:
                out.append(("again", last, not now[last]))  # right if the step really did not hold
            elif STEPS.index(key) > STEPS.index(last):
                between = STEPS[STEPS.index(last):STEPS.index(key)]
                missing = [k for k in between if not now[k]]
                out.append(("on", last, not missing, missing))
        last = key
    return out


if __name__ == "__main__":
    total = dict(on_right=0, on_wrong=0, again_right=0, again_wrong=0)
    for pattern in sys.argv[1:]:
        for folder in sorted(glob.glob(pattern)):
            notes = []
            for d in one(folder):
                if d[0] == "on":
                    total["on_right" if d[2] else "on_wrong"] += 1
                    if not d[2]:
                        notes.append("went on from %s with %s not done" % (d[1], ", ".join(d[3])))
                else:
                    total["again_right" if d[2] else "again_wrong"] += 1
                    if not d[2]:
                        notes.append("did %s again although it was done" % d[1])
            print("%-28s %s" % (pathlib.Path(folder).name, "; ".join(notes) or "every decision right"))
    print("\nwent on to a later step: %d times, rightly %d, with a step not done %d" % (
        total["on_right"] + total["on_wrong"], total["on_right"], total["on_wrong"]))
    print("started the same step again: %d times, rightly %d, although it was done %d" % (
        total["again_right"] + total["again_wrong"], total["again_right"], total["again_wrong"]))
