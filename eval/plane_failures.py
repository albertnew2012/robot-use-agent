"""How the policy's failed tries end, from the traces of runs without an agent.

    python3 eval/plane_failures.py "runs/skills-51*"

Best read on runs of eval/plane_eval.py --mode skills --tidy, where every step is tried once from a scene that is
in order. For each try that did not reach its goal: did the hand ever hold the step's part, was it still holding
it at the end, or was the part let go somewhere else.
"""
import json, glob, math, collections, sys
STEPS = ["body", "tail_screw", "tail_tight", "tail_drill", "wing", "wing_screw", "wing_tight", "wing_drill"]
SENT = {"put the airplane body on the wheel base": ["body"], "put a screw in the tail hole": ["tail_screw"],
        "tighten the tail screw with the drill": ["tail_tight"], "put the drill back in its stand": ["tail_drill", "wing_drill"],
        "put the top wing on the airplane body": ["wing"], "put a screw in the wing hole": ["wing_screw"],
        "tighten the wing screw with the drill": ["wing_tight"]}
PART = {"body": "body", "wing": "top_wing", "tail_screw": "screw", "wing_screw": "screw", "tail_tight": "drill", "wing_tight": "drill", "tail_drill": "drill", "wing_drill": "drill"}
kinds = collections.defaultdict(collections.Counter); detail = []
for folder in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "runs/skills-51*")):
    ev = [json.loads(l) for l in open(folder + "/events.jsonl")]
    tr = [json.loads(l) for l in open(folder + "/trace.jsonl")]
    done = set(); i = 0
    while i < len(ev):
        e = ev[i]
        if e.get("call") == "wam_act":
            keys = SENT[e["args"]["prompt"]]; key = next((k for k in keys if k not in done), keys[-1])
            start = e["step"]; end = None; reason = None; ok = False; undone = False; missed = 0; dropped = 0
            j = i + 1
            while j < len(ev) and ev[j].get("call") != "wam_act":
                x = ev[j]
                if x.get("stage_done") == key and x.get("by") == "policy": ok = True
                if x.get("stage_undone") == key and x.get("during") == "policy": ok = False; undone = True
                if "event" in x and x["event"].startswith("policy") and "ended" in x["event"] and end is None:
                    end = x["step"]; reason = x["event"].split("ended: ")[1]
                if "event" in x and end is None and "MISSED" in x["event"]: missed += 1
                if "event" in x and end is None and ("DROPPED" in x["event"] or "dropped" in x["event"]): dropped += 1
                if x.get("stage_done"): done.add(x["stage_done"])
                j += 1
            if not ok and end is not None:
                rows = [r for r in tr if start < r["step"] <= end and r["kind"] == "policy"]
                part = PART[key]
                held = [r["held"] for r in rows]
                had = [h is not None and h.startswith(part) for h in held]
                other = [h for h in held if h is not None and not h.startswith(part)]
                if undone:
                    kind = "reached the goal and undid it"
                elif not any(had):
                    kind = "took another part" if other else ("closed beside the part" if missed else "never closed on the part")
                elif had[-1]:
                    kind = "still holding it at the end"
                else:
                    kind = "let it go in the wrong place"
                kinds[key][kind] += 1
                detail.append((folder[-4:], key, reason, kind, "missed %d" % missed))
            i = j
        else:
            i += 1
for d in detail: print(*d)
print()
for k in STEPS:
    if kinds[k]: print("%-11s" % k, dict(kinds[k]))
tot = collections.Counter()
for k in kinds: tot.update(kinds[k])
print("all", dict(tot))
