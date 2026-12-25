"""Can the agent's model tell from pictures alone whether a step's goal holds?

In the agent runs every answer of watch carries a description of the scene read from the simulator ("screw_1: in
the tail hole, tightened"). This asks what the pictures by themselves would give.

    python3 eval/plane_probe.py make --seeds 5200:5220 --url http://127.0.0.1:8930     # needs a plane server with
                                                         # the agent's cameras, a policy and --free-programs
    python3 eval/plane_probe.py ask                      # needs Ollama with the agent's model

make  runs the policy step by step on new layouts (as eval/plane_eval.py --mode skills --tidy does) and saves the
      pictures of the three cameras with the truth: before each try (the goal does not hold yet), and after it
      (the goal holds, or the try failed). A failed step is then done by program.
ask   shows the model the pictures of one moment with the step's sentence and goal, and asks whether the goal
      holds. Prints how often it is right, by step and by kind of moment.

Samples: data/plane_probe/samples.jsonl with PNG files beside it. Answers: runs/probe-TAG.jsonl.
"""
import argparse
import base64
import collections
import json
import pathlib
import random
import sys
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from plane_eval import STAGES, Robot  # noqa: E402

GOALS = {
    "body": "the blue airplane body lies down in the tray of the red wheel base (not beside it, not askew on its rim, not in the gripper)",
    "tail_screw": "a grey screw stands in the tail hole of the body (the hole at the end without the propeller), and the gripper has let go of it",
    "tail_tight": "the screw in the tail hole has been driven down by the drill: its head no longer stands 10 mm above the body but sits low on it",
    "tail_drill": "the turquoise drill stands upright in its beige stand, and the gripper has let go of it",
    "wing": "the red top wing lies flat on the body between the two ridges, with its white knob toward the tail, and the gripper has let go of it",
    "wing_screw": "a grey screw stands in the hole of the top wing, and the gripper has let go of it",
    "wing_tight": "the screw in the wing hole has been driven down by the drill: its head no longer stands 10 mm above the wing but sits low on it",
    "wing_drill": "the turquoise drill stands upright in its beige stand, and the gripper has let go of it",
}
SCENE = """You watch a robot arm assemble a toy airplane on a white table. The parts: a red wheel base (a cross with a tray in \
the middle and black wheels), a blue airplane body that goes into the tray, a red top wing with a small white knob that goes on \
the body, four grey screws that start in a beige rack, and a turquoise toy drill that starts in a beige stand. A screw is first \
put into a hole, where its head stands 10 mm high, and is then driven down with the drill.
You get three pictures of the same moment: from the front, from the camera on the robot's wrist (looking down past the two \
black fingers), and from above."""
ASK = """The robot was told: "%s".
The goal of this step: %s.
Does the goal of this step hold in these pictures? Answer with one JSON object and nothing else:
{"saw": "<one sentence on what you see of the parts this step is about>", "holds": true or false}"""
CAMERAS = ("agentview", "wrist", "birdview")


def make(args):
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    robot = Robot(args.url)
    first, last = (int(v) for v in args.seeds.split(":"))

    def save(seed, i, key, prompt, kind):
        name = "%d_%d_%s_%s" % (seed, i + 1, key, kind)
        for cam, data in robot.call("images").items():
            if cam in CAMERAS:
                (out / ("%s_%s.png" % (name, cam))).write_bytes(base64.b64decode(data))
        scene = robot.call("scene")
        row = dict(name=name, seed=seed, step=i + 1, key=key, prompt=prompt, kind=kind, holds=bool(robot.score()["stages"].get(key)),
                   where={k: v["where"] for k, v in scene["objects"].items()})
        with open(out / "samples.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    for seed in range(first, last):
        robot.call("reset", seed=seed, run="probe-%d" % seed)
        line = ""
        for i, (key, prompt) in enumerate(STAGES):
            save(seed, i, key, prompt, "before")
            ok = robot.run_policy(prompt, args.seconds, lambda: bool(robot.score()["stages"].get(key)), key.endswith("_tight"))
            row = save(seed, i, key, prompt, "after")
            line += "P" if row["holds"] else "x"
            if not row["holds"]:
                robot.call("tidy")
                robot.call("plane_program", name=key)
                if not robot.score()["stages"].get(key):
                    line += "-"
                    break
        print("layout %d: %s" % (seed, line), flush=True)


def ask_model(model, url, text, pictures, think):
    body = dict(model=model, stream=False, think=think, options=dict(num_ctx=8192, temperature=0, num_predict=400),
                messages=[dict(role="system", content=SCENE), dict(role="user", content=text, images=pictures)])
    request = urllib.request.Request(url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as r:
        return json.load(r)["message"]["content"]


def read_answer(text):
    start, end = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[start:end + 1])
    except ValueError:
        low = text.lower()
        return dict(saw=text[:200], holds=("true" in low and "false" not in low))


def ask(args):
    folder = pathlib.Path(args.out)
    samples = [json.loads(l) for l in open(folder / "samples.jsonl")]
    rng = random.Random(0)
    # every "after" moment; of the easy "before" moments only a share
    samples = [s for s in samples if s["kind"] == "after" or rng.random() < args.before]
    if args.limit:
        samples = samples[:args.limit]
    cams = args.cameras.split(",")
    out = pathlib.Path("runs") / ("probe-%s.jsonl" % args.tag)
    done = {json.loads(l)["name"] for l in open(out)} if out.exists() else set()
    for n, s in enumerate(samples):
        if s["name"] in done:
            continue
        pictures = [base64.b64encode((folder / ("%s_%s.png" % (s["name"], c))).read_bytes()).decode() for c in cams]
        start = time.time()
        text = ask_model(args.model, args.ollama, ASK % (s["prompt"], GOALS[s["key"]]), pictures, args.think)
        answer = read_answer(text)
        row = dict(name=s["name"], key=s["key"], kind=s["kind"], holds=s["holds"], said=bool(answer.get("holds")), saw=answer.get("saw"),
                   seconds=round(time.time() - start, 1))
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("%3d of %d  %-28s truth %-5s said %-5s %4.1f s  %s" % (n + 1, len(samples), s["name"], s["holds"], row["said"], row["seconds"],
                                                                     (row["saw"] or "")[:90]), flush=True)
    table(out)


def table(path):
    rows = [json.loads(l) for l in open(path)]
    kinds = [("before the try (goal does not hold)", lambda r: r["kind"] == "before"),
             ("after a try that reached the goal", lambda r: r["kind"] == "after" and r["holds"]),
             ("after a try that failed", lambda r: r["kind"] == "after" and not r["holds"])]
    print("\nRight answers of %d (%s)\n" % (len(rows), path))
    print("| Step | " + " | ".join(k for k, _ in kinds) + " |")
    print("|---|" + "---|" * len(kinds))
    keys = list(collections.OrderedDict.fromkeys(k for k, _ in STAGES))
    for key in keys + ["all"]:
        cells = []
        for _, pick in kinds:
            some = [r for r in rows if pick(r) and (key == "all" or r["key"] == key)]
            cells.append("%d of %d" % (sum(r["said"] == r["holds"] for r in some), len(some)) if some else "")
        print("| %s | %s |" % (key, " | ".join(cells)))
    yes = [r for r in rows if r["said"]]
    print("\nsaid 'holds' %d times, rightly %d times; mean %.1f s an answer" % (len(yes), sum(r["holds"] for r in yes),
                                                                                 sum(r["seconds"] for r in rows) / max(len(rows), 1)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["make", "ask", "table"])
    ap.add_argument("--seeds", default="5200:5220")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--url", default="http://127.0.0.1:8930")
    ap.add_argument("--out", default="data/plane_probe")
    ap.add_argument("--model", default="qwen3.8-agent")
    ap.add_argument("--ollama", default="http://localhost:11434")
    ap.add_argument("--think", default="false", help="false, low, medium: how much the model may think first")
    ap.add_argument("--cameras", default="agentview,wrist,birdview")
    ap.add_argument("--before", type=float, default=0.25, help="share of the easy 'before' moments that is asked")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="pictures")
    args = ap.parse_args()
    args.think = False if args.think == "false" else args.think
    if args.what == "make":
        make(args)
    elif args.what == "ask":
        ask(args)
    else:
        table(pathlib.Path("runs") / ("probe-%s.jsonl" % args.tag))
