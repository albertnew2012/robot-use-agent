"""Join several agent runs into one film, as in the GR00T 2 demo: an episode counter and the share of time per part.

    .venv/bin/python make_session_video.py out.mp4 RUN [RUN ...]        RUN is a tag from run_case.sh, such as v3-moka
    A run may carry its own title for the panel on the right: "sight-5103=AGENT: QWEN 3.8, told by a depth camera".
"""
import json
import os
import pathlib
import subprocess
import sys

out, tags = sys.argv[1], sys.argv[2:]
folder = pathlib.Path("tmp/session")
folder.mkdir(parents=True, exist_ok=True)
parts = []
for i, tag in enumerate(tags):
    tag, _, title = tag.partition("=")
    lines = open("runs/%s.txt" % tag).read().split("\n")
    score = json.loads(lines[1])
    won = score["success_now"] or (score["success_ever"] and score.get("success_at_rest", False))
    part = folder / ("%02d.mp4" % i)
    if "stages" in score:  # the toy airplane: how many of its eight steps hold
        verdict = "ASSEMBLED" if score["success_now"] else "not assembled: %d of 8 steps hold" % sum(score["stages"].values())
    else:
        verdict = "SUCCESS" if won else "not solved"
    subprocess.run([sys.executable, "make_run_video.py", "runs/%s.jsonl" % tag, score["log"], str(part),
                    "Simulator's verdict: %s" % verdict, "EPISODE %d / %d" % (i + 1, len(tags))], check=True,
                   env=dict(os.environ, **({"FILM_TITLE": title} if title else {})))
    parts.append(part)
(folder / "list.txt").write_text("".join("file '%s'\n" % p.resolve() for p in parts))
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(folder / "list.txt"), "-c", "copy", out], check=True)
print(out)
