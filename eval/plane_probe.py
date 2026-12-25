"""Can the agent's model tell from pictures alone whether a step's goal holds?

In the agent runs every answer of watch carries a description of the scene read from the simulator ("screw_1: in
the tail hole, tightened"). This asks what the pictures by themselves would give.

    ./run_plane.sh --seed 5200 --policy small:checkpoints/small_v5/policy.pt --port 8930 --no-oracle
    python3 eval/plane_probe.py make --seeds 5200:5220 --url http://127.0.0.1:8930
    python3 eval/plane_probe.py ask                      # needs Ollama with the agent's model

make  runs the policy step by step on new layouts and saves pictures with the truth (from the judge's /eval, which
      the agent never sees): before each try (the goal does not hold yet), and after it. A failed step is then
      done by program. Two ways to pick the moment after a try:
      --when paused (default; server with --no-oracle): as the pictures-only agent meets it. The server pauses the
          policy when the gripper lets go of what it held. The arm then goes home, out of the way, for the
          pictures from the front and from above, and comes back over the place of the step for a close-up from
          the wrist camera. A tightening runs its full time (no report from the drill) and the arm then goes home
          with the drill. A try that ends with the time up and no letting go is pictured as it stands.
      --when goal (server with the truth on): the instant the goal first holds. The hand is then still over
          the part and hides it; kept because the first numbers were taken this way.
sight the same kinds of moment judged by the depth camera's measurement (the server's sight call) instead of
      by the model: python3 eval/plane_probe.py sight --seeds 5200:5240 --tag sight ; then: table --tag sight
ask   shows the model the pictures of one moment with the step's sentence and goal, and asks whether the goal
      holds. Prints how often it is right, by step and by kind of moment.

Samples: OUT/samples.jsonl with PNG files beside it (--out, default data/plane_probe2). Answers: runs/probe-TAG.jsonl.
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
    "body": "the blue airplane body sits in the tray on the middle of the red wheel base (not on the table beside it, not askew "
            "across its rim, not in the gripper)",
    "tail_screw": "a grey screw stands upright in the tail hole of the body (the hole at the end away from the yellow nose)",
    "tail_tight": "the screw in the tail hole has been driven down by the drill: its head no longer stands 10 mm above the body but sits low on it",
    "tail_drill": "the turquoise drill stands upright in its beige stand, and the gripper has let go of it",
    "wing": "the red top wing lies flat on the blue body between the two ridges, with its white knob toward the tail (not on the "
            "table, not askew, not in the gripper)",
    "wing_screw": "a grey screw stands upright in the hole of the top wing, and the top wing lies on the body",
    "wing_tight": "the screw in the wing hole has been driven down by the drill: its head no longer stands 10 mm above the wing but sits low on it",
    "wing_drill": "the turquoise drill stands upright in its beige stand, and the gripper has let go of it",
}
PLACES = {"body": "wheel_base", "tail_screw": "tail_hole", "tail_drill": "drill", "wing": "top_wing", "wing_screw": "wing_hole",
          "wing_drill": "drill"}  # where the wrist camera goes for the close-up
SCENE = """You watch a robot arm assemble a toy airplane on a white table. The parts: a red wheel base (a cross with a tray in \
the middle and black wheels), a blue airplane body that goes into the tray, a red top wing with a small white knob that goes on \
the body, four grey screws that start in a beige rack, and a turquoise toy drill that starts in a beige stand. A screw is first \
put into a hole, where its head stands 10 mm high, and is then driven down with the drill."""
ASK = """The robot was told: "%s".
The goal of this step: %s.
You get %d pictures, in this order: %s.
Does the goal of this step hold in these pictures? Answer with one JSON object and nothing else:
{"saw": "<one sentence on what you see of the parts this step is about>", "holds": true or false}"""
CAMERAS = {"agentview": "from the front", "birdview": "from above",
           "wrist": "from the camera on the robot's wrist (looking down past the two black fingers)",
           "closeup": "a close-up taken a moment later by the camera on the robot's wrist, held straight above the place this step "
                      "is about (looking down past the two black fingers)"}


def make(args):
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    robot = Robot(args.url)
    first, last = (int(v) for v in args.seeds.split(":"))

    def shoot(name, cams, rename=None):
        for cam, data in robot.call("images").items():
            if cam in cams:
                (out / ("%s_%s.png" % (name, rename or cam))).write_bytes(base64.b64decode(data))

    def save(seed, i, key, prompt, kind, ended=None):
        name = "%d_%d_%s_%s" % (seed, i + 1, key, kind)
        pictures = ["agentview", "wrist", "birdview"]
        if kind == "after" and args.when == "paused":
            if ended == "let go" or key.endswith("_tight"):
                robot.call("home")  # out of the way; after a tightening the drill, if it is in the hand, comes along
                pictures = ["agentview", "birdview"]
        shoot(name, pictures)
        holds = bool(robot.score()["stages"].get(key))
        if kind == "after" and ended == "let go" and key in PLACES:
            robot.call("plane_program", name="approach", thing=PLACES[key])
            shoot(name, ["wrist"], "closeup")
            pictures.append("closeup")
            robot.call("home")
        row = dict(name=name, seed=seed, step=i + 1, key=key, prompt=prompt, kind=kind, ended=ended, holds=holds, pictures=pictures)
        if bool(robot.score()["stages"].get(key)) != holds:
            row["changed"] = True  # the looking itself moved something: not asked
        with open(out / "samples.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def run(prompt):
        """Until the server pauses the policy or its time is up. Returns why it ended."""
        robot.call("wam_act", prompt=prompt, max_seconds=args.seconds)
        while True:
            report = robot.call("watch", seconds=2)
            if report["motion"]["state"] != "running":
                break
        robot.call("stop_wam")
        return report["motion"].get("reason")

    for seed in range(first, last):
        robot.call("reset", seed=seed, run="probe-%s-%d" % (args.when, seed))
        line = ""
        for i, (key, prompt) in enumerate(STAGES):
            save(seed, i, key, prompt, "before")
            if args.when == "paused":
                ended = run(prompt)
            else:
                robot.run_policy(prompt, args.seconds, lambda: bool(robot.score()["stages"].get(key)), key.endswith("_tight"))
                ended = "goal"
            row = save(seed, i, key, prompt, "after", ended)
            line += "P" if row["holds"] else "x"
            if not row["holds"]:
                robot.call("tidy")
                robot.call("plane_program", name=key)
                if not robot.score()["stages"].get(key):
                    line += "-"
                    break
        print("layout %d: %s" % (seed, line), flush=True)


def sight(args):
    """The same kinds of moment, judged by the depth camera's measurement (robot/plane_sight.py) instead of by the
    model: before each try and after it, the server's sight call says which steps hold, and the judge's /eval says
    which really do. Server with --no-oracle, as for make --when paused."""
    robot = Robot(args.url)
    out = pathlib.Path("runs") / ("probe-%s.jsonl" % args.tag)
    dumps = pathlib.Path("tmp/sight/probe").resolve()
    dumps.mkdir(parents=True, exist_ok=True)
    first, last = (int(v) for v in args.seeds.split(":"))

    def look(seed, i, key, kind, ended=None):
        name = "%d_%d_%s_%s" % (seed, i + 1, key, kind)
        was, start = bool(robot.score()["stages"].get(key)), time.time()
        report = robot.call("sight", dump=str(dumps / (name + ".npz")))
        holds = bool(robot.score()["stages"].get(key))
        row = dict(name=name, key=key, kind=kind, ended=ended, holds=holds, said=bool(report["steps"].get(key)),
                   seconds=round(time.time() - start, 1), measured=report["objects"], notes=report.get("notes"))
        if was != holds:
            row["changed"] = True  # the looking itself moved something
        if row["said"] == holds:
            (dumps / (name + ".npz")).unlink()  # kept only where measurement and truth differ
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    for seed in range(first, last):
        robot.call("reset", seed=seed, run="probe-sight-%d" % seed)
        line = ""
        for i, (key, prompt) in enumerate(STAGES):
            look(seed, i, key, "before")
            robot.call("wam_act", prompt=prompt, max_seconds=args.seconds)
            while True:
                report = robot.call("watch", seconds=2)
                if report["motion"]["state"] != "running":
                    break
            robot.call("stop_wam")
            row = look(seed, i, key, "after", report["motion"].get("reason"))
            line += ("P" if row["holds"] else "x") + ("" if row["said"] == row["holds"] else "!")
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
    samples = [s for s in samples if not s.get("changed") and (s["kind"] == "after" or rng.random() < args.before)]
    if args.limit:
        samples = samples[:args.limit]
    only = args.cameras.split(",") if args.cameras else None
    out = pathlib.Path("runs") / ("probe-%s.jsonl" % args.tag)
    done = {json.loads(l)["name"] for l in open(out)} if out.exists() else set()
    for n, s in enumerate(samples):
        if s["name"] in done:
            continue
        cams = [c for c in s.get("pictures", ["agentview", "wrist", "birdview"]) if not only or c in only]
        pictures = [base64.b64encode((folder / ("%s_%s.png" % (s["name"], c))).read_bytes()).decode() for c in cams]
        start = time.time()
        text = ask_model(args.model, args.ollama, ASK % (s["prompt"], GOALS[s["key"]], len(cams), "; ".join(CAMERAS[c] for c in cams)), pictures, args.think)
        answer = read_answer(text)
        row = dict(name=s["name"], key=s["key"], kind=s["kind"], ended=s.get("ended"), holds=s["holds"], said=bool(answer.get("holds")),
                   saw=answer.get("saw"), pictures=cams,
                   seconds=round(time.time() - start, 1))
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("%3d of %d  %-28s truth %-5s said %-5s %4.1f s  %s" % (n + 1, len(samples), s["name"], s["holds"], row["said"], row["seconds"],
                                                                     (row["saw"] or "")[:90]), flush=True)
    table(out)


def table(path):
    rows = [json.loads(l) for l in open(path)]
    if any(r.get("ended") in ("let go", "timeout") for r in rows):  # pictured as the pictures-only agent meets it
        tight = lambda r: r["key"].endswith("_tight")  # noqa: E731
        after = lambda r: r["kind"] == "after" and not tight(r)  # noqa: E731
        kinds = [("before the try", lambda r: r["kind"] == "before"),
                 ("let go, goal holds", lambda r: after(r) and r.get("ended") == "let go" and r["holds"]),
                 ("let go, goal does not hold", lambda r: after(r) and r.get("ended") == "let go" and not r["holds"]),
                 ("time up without letting go", lambda r: after(r) and r.get("ended") != "let go"),
                 ("tightening over, screw driven", lambda r: r["kind"] == "after" and tight(r) and r["holds"]),
                 ("tightening over, screw not driven", lambda r: r["kind"] == "after" and tight(r) and not r["holds"])]
    else:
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
    ap.add_argument("what", choices=["make", "ask", "sight", "table"])
    ap.add_argument("--seeds", default="5200:5220")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--url", default="http://127.0.0.1:8930")
    ap.add_argument("--out", default="data/plane_probe2")
    ap.add_argument("--when", default="paused", choices=["paused", "goal"], help="make: which moment after a try is pictured")
    ap.add_argument("--model", default="qwen3.8-agent")
    ap.add_argument("--ollama", default="http://localhost:11434")
    ap.add_argument("--think", default="false", help="false, low, medium: how much the model may think first")
    ap.add_argument("--cameras", default="", help="ask: show only these of a moment's pictures, e.g. agentview,birdview")
    ap.add_argument("--before", type=float, default=0.25, help="share of the easy 'before' moments that is asked")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="paused")
    args = ap.parse_args()
    args.think = False if args.think == "false" else args.think
    if args.what == "make":
        make(args)
    elif args.what == "ask":
        ask(args)
    elif args.what == "sight":
        sight(args)
    else:
        table(pathlib.Path("runs") / ("probe-%s.jsonl" % args.tag))
