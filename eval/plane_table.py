"""The toy airplane: the policy without an agent against the policy with the agent, as one table.

    python3 eval/plane_table.py "plane-agent-*" [runs/plane-steps.jsonl runs/plane-whole.jsonl ...]

Arguments that end in .jsonl are results of eval/plane_eval.py; the others are tags (or patterns) of agent runs
made with run_plane_case.sh. Who finished a step is what the simulator noted when the step's goal first held.
"""
import glob
import json
import pathlib
import re
import sys

STEPS = ["body", "tail_screw", "tail_tight", "tail_drill", "wing", "wing_screw", "wing_tight", "wing_drill"]


def median(values):
    """The middle value; of an even count, the mean of the two in the middle."""
    v = sorted(values)
    return 0 if not v else v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2


def alone(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = list({r["seed"]: r for r in rows}.values())  # a layout run twice counts once: the last run
    return dict(name=pathlib.Path(path).stem, layouts=len(rows), assembled=sum(r["success"] for r in rows),
                steps=sum(r["steps_done"] for r in rows), by_policy=sum(r["steps_done"] for r in rows), by_program=0,
                wrong=0, seconds=median([r["sim_seconds"] for r in rows]), kind="simulated")


def with_agent(tags, name):
    out = dict(name=name, layouts=0, assembled=0, steps=0, by_policy=0, by_program=0, wrong=0, kind="wall clock")
    seconds = []
    for tag in tags:
        head = open("runs/%s.txt" % tag).read().split("\n")
        s, took = json.loads(head[1]), int(re.search(r", (\d+) s,", head[0]).group(1))
        claim = ""
        for line in open("runs/%s.jsonl" % tag):
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("type") == "result":
                claim = e.get("result") or claim
        admits = bool(re.search(r"\b(not (been )?(solved|complete|completed|assembled|reached|achieved|finished)|failed|unable|could not|cannot be|incomplete)", claim[:600], re.I))
        holds = [k for k in STEPS if s["stages"].get(k)]
        # A step counts as a program's if the agent gave it to one (cap_do_step). The server's own note of who
        # was moving when a goal first held would also say "program" for a part that settled into its seat while
        # the hand was moved away for a look, as happens in the runs without the simulator's description.
        given = set(re.findall(r'CALL \d+\s+cap_do_step .*?"step": "(\w+)"', "\n".join(head)))
        by = ["program" if k in given else "policy" for k in holds]
        won = bool(s["success_now"])
        out["layouts"] += 1
        out["assembled"] += won
        out["steps"] += len(holds)
        out["by_policy"] += by.count("policy")
        out["by_program"] += by.count("program")
        if claim.startswith("API Error"):  # the run broke off: nothing was claimed
            claim = ""
        out["wrong"] += bool(claim) and not admits and not won
        seconds.append(took)
        print("%-28s %-13s %4d s  steps %d of 8 (policy %d, program %d), policy starts %d%s" % (
            tag, "ASSEMBLED" if won else "not assembled", took, len(holds), by.count("policy"), by.count("program"),
            sum(s.get("policy_starts", {}).values()), "" if won or not claim else "  SAYS IT FAILED" if admits else "  CLAIMED DONE"))
    out["seconds"] = median(seconds)
    return out


def main():
    rows, tags = [], []
    for a in sys.argv[1:]:
        if a.endswith(".jsonl"):
            rows.append(alone(a))
        else:
            tags += sorted(pathlib.Path(p).stem for p in glob.glob("runs/%s.txt" % a))
    if tags:
        rows.append(with_agent(tags, "with the agent"))
    print('\n| Setting | Layouts | Assembled | Steps that hold, of 8 | ... by the policy | ... by a program | Wrong "done" | Median time |')
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        n = max(r["layouts"], 1)
        print("| %s | %d | %d | %.1f | %.1f | %.1f | %d | %d s (%s) |" % (
            r["name"], r["layouts"], r["assembled"], r["steps"] / n, r["by_policy"] / n, r["by_program"] / n, r["wrong"], r["seconds"], r["kind"]))


if __name__ == "__main__":
    main()
