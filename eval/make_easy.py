"""Pick episodes that pi0.5 solved alone, to check that the agent does no harm.  make_easy.py COUNT FOLDER..."""
import hashlib
import json
import pathlib
import sys

found = {}
for folder in map(pathlib.Path, sys.argv[2:]):
    suite, first = folder.name.rsplit("_", 1)
    if "+" in suite or not (folder / "episodes.jsonl").exists():
        continue
    for line in open(folder / "episodes.jsonl"):
        e = json.loads(line)
        if e["success"]:
            name = "easy-%s-t%d-e%d" % (suite.replace("libero_", ""), e["task_id"], e["trial"])
            found[name] = dict(suite=suite, task_id=e["task_id"], episode=e["trial"], resets=e["trial"] - int(first) + 1,
                               what=e["task"], split="easy", steps_alone=e["steps"])
rank = lambda n: hashlib.sha256(n.encode()).hexdigest()
# The same number from every suite, in an order that nobody chose.
suites = sorted({c["suite"] for c in found.values()})
per = int(sys.argv[1]) // len(suites)
picked = [n for s in suites for n in sorted((n for n in found if found[n]["suite"] == s), key=rank)[:per]]
print("{\n" + ",\n".join("  %s: %s" % (json.dumps(n), json.dumps(found[n])) for n in picked) + "\n}")
