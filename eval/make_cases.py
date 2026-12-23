"""Turn failed episodes of an openpi-pytorch evaluation into named cases, split at random into `dev` and `test`.

    python3 eval/make_cases.py FOLDER... > eval/new_cases.json

Each FOLDER holds one run's episodes.jsonl and is named <suite>_<first trial>,
or <suite>+words_<first trial> if the instructions were reworded. LIBERO redraws the furniture at every
reset, so a case also needs how many resets its environment had seen by then. Cases are only candidates until pi0.5
has failed them again on its own with more time (eval/alone.py).
"""
import hashlib
import json
import pathlib
import sys

WORDS = json.loads((pathlib.Path.home() / "Desktop/openpi-pytorch/assets/language_tests/libero_goal_paraphrase.json").read_text())
cases = {}
for folder in map(pathlib.Path, sys.argv[1:]):
    if not (folder / "episodes.jsonl").exists():
        continue
    suite, first = folder.name.rsplit("_", 1)
    suite, _, words = suite.partition("+")
    for line in open(folder / "episodes.jsonl"):
        e = json.loads(line)
        if e["success"]:
            continue
        name = "%s%s-t%d-e%d" % (suite.replace("libero_", ""), "-" + words if words else "", e["task_id"], e["trial"])
        cases[name] = dict(suite=suite, task_id=e["task_id"], episode=e["trial"], resets=e["trial"] - int(first) + 1, what=e["task"])
        if words:
            cases[name]["task"] = WORDS[e["task"]]
for n in cases:  # decided by the name alone: it cannot be tuned, and stays the same when more cases arrive
    cases[n]["split"] = "dev" if int(hashlib.sha256(n.encode()).hexdigest(), 16) % 2 == 0 else "test"
print("{\n" + ",\n".join("  %s: %s" % (json.dumps(n), json.dumps(cases[n])) for n in sorted(cases)) + "\n}")
