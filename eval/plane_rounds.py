"""What the policy did by itself in each round of takeover recording, as a table.

    python3 eval/plane_rounds.py data/plane_fix1 data/plane_fix2 ...

Reads the log.txt files that train/record_plane_fixes.py writes: one line per layout, one letter per step.
P: the policy brought the step to its goal. s, t: it stood still, or its time ran out, and a program took over.
e: it was cut off at a moment picked at random (not counted as a try). ".": the step was done by program without
the policy trying. "-": the program did not manage either, and the layout ended there.
"""
import glob
import re
import sys

SIX = ["body", "tail screw", "tighten tail", "wing", "wing screw", "tighten wing"]
EIGHT = ["body", "tail screw", "tighten tail", "drill back", "wing", "wing screw", "tighten wing", "drill back"]
rows = []
for folder in sys.argv[1:]:
    lines = [m.group(1) for f in sorted(glob.glob(folder + "/w*/log.txt")) for m in (re.search(r"steps (\S+) success", l) for l in open(f)) if m]
    if not lines:
        continue
    names = EIGHT if max(len(l) for l in lines) > 6 else SIX
    done, tried = [0] * len(names), [0] * len(names)
    for line in lines:
        for i, c in enumerate(line):
            if c in "Pst":
                tried[i] += 1
                done[i] += c == "P"
    rows.append((folder, len(lines), sum(l == "P" * len(names) for l in lines), names, done, tried))
for folder, n, whole, names, done, tried in rows:
    print("\n%s: %d layouts; every step by the policy in %d" % (folder, n, whole))
    print("| " + " | ".join(names) + " |")
    print("|" + "---|" * len(names))
    print("| " + " | ".join("%d of %d" % (d, t) for d, t in zip(done, tried)) + " |")
