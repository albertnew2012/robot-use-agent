"""One line per agent run, and totals.   python3 eval/table.py TAG...     (or a glob pattern in quotes)"""
import glob
import json
import pathlib
import re
import sys

tags = [t for a in sys.argv[1:] for t in (sorted(pathlib.Path(p).stem for p in glob.glob("runs/%s.txt" % a)) or [a])]
rows, solved, false_claims, seconds = [], 0, 0, []
for tag in tags:
    if not pathlib.Path("runs/%s.txt" % tag).exists():
        print("%-34s not run" % tag)
        continue
    head = open("runs/%s.txt" % tag).read().split("\n")
    s, took = json.loads(head[1]), int(re.search(r", (\d+) s,", head[0]).group(1))
    won = s["success_now"] or (s["success_ever"] and s.get("success_at_rest", False))
    starts, finisher, programs, claim = 0, "-", 0, ""
    for line in open("runs/%s.jsonl" % tag):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") == "result":
            claim = e.get("result") or claim
        for c in e["message"]["content"] if e.get("type") == "assistant" else []:
            if c["type"] == "tool_use":
                n = c["name"].replace("mcp__robot__", "")
                starts += n == "wam_act"
                programs += n.startswith(("cap_", "run_"))
                if n == "wam_act":
                    finisher = "policy"
                elif n in ("cap_pick_and_place", "cap_open_drawer", "cap_close_drawer", "run_program", "run_saved_program", "set_gripper"):
                    finisher = "program"
    # An agent that ends by itself says it is done, unless it admits that it failed.
    admits = bool(re.search(r"\b(not (been )?(solved|complete|reached|achieved)|failed to|unable|could not|incomplete)", claim[:400], re.I))
    says_done = bool(claim) and not admits
    solved, false_claims = solved + bool(won), false_claims + (says_done and not won)
    seconds.append(took)
    print("%-34s %-10s %4d s  policy starts %d, programs %d, last to act: %-8s%s" % (
        tag, "SOLVED" if won else "not solved", took, starts, programs, finisher, "" if won or not claim else "  SAYS IT FAILED" if admits else "  CLAIMED DONE"))
if seconds:
    print("\n%d of %d solved, %d false claims, median %d s" % (solved, len(seconds), false_claims, sorted(seconds)[len(seconds) // 2]))
