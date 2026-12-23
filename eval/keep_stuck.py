"""Write eval/cases_dev.json and eval/cases_test.json: the failures that pi0.5 did not solve alone within 50 s either.

    python3 eval/keep_stuck.py ALL_CASES.json FOLDER_OF_ALONE_RESULTS
"""
import json
import pathlib
import sys

cases, results = json.load(open(sys.argv[1])), pathlib.Path(sys.argv[2])
for split in ("dev", "test"):
    keep = {}
    for n, c in sorted(cases.items()):
        f = results / n / "alone.json"
        if c["split"] == split and f.exists() and not json.loads(f.read_text())["solved"]:
            keep[n] = c
    out = pathlib.Path(__file__).parent / ("cases_%s.json" % split)
    out.write_text("{\n" + ",\n".join("  %s: %s" % (json.dumps(n), json.dumps(c)) for n, c in keep.items()) + "\n}\n")
    print(split, len(keep))
