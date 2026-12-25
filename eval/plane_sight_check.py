"""How good is the depth camera's measurement (robot/plane_sight.py), and how much sensor noise does it stand?

    ~/isaaclab-env/bin/python eval/plane_sight_check.py [--tag sight] [--noise 0,1,2,4] [--show]

Needs numpy and scipy (the Isaac environment has both); no simulator.

`eval/plane_probe.py sight` saves, for every moment it looks at, what the judge says (runs/probe-TAG.jsonl) and the
camera's data (data/plane_sight/NAME.npz: colours, depth, lens matrix, camera pose). This measures every moment
again with the code as it stands and counts where measurement and truth differ, by kind of moment.

--noise  depth noise in millimetres, added to every pixel before measuring (Gaussian, independent from pixel to
         pixel; a real sensor's errors also hang together over a patch, which this does not imitate). The
         simulator's depth has none. One line of counts for each value.
--smooth side of a median filter run over the depth picture before measuring (the usual first step with a real
         depth camera), e.g. 5.
--show   what was measured at each moment that differs.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here))
sys.path.insert(0, str(here.parent / "robot"))
import plane_sight  # noqa: E402

KINDS = [("before the try", lambda r: r["kind"] == "before"),
         ("let go, goal holds", lambda r: r["kind"] == "after" and not tight(r) and r.get("ended") == "let go" and r["holds"]),
         ("let go, goal does not hold", lambda r: r["kind"] == "after" and not tight(r) and r.get("ended") == "let go" and not r["holds"]),
         ("time up without letting go", lambda r: r["kind"] == "after" and not tight(r) and r.get("ended") != "let go"),
         ("tightening over, screw driven", lambda r: r["kind"] == "after" and tight(r) and r["holds"]),
         ("tightening over, screw not driven", lambda r: r["kind"] == "after" and tight(r) and not r["holds"])]


def tight(r):
    return r["key"].endswith("_tight")


def measured(rows, dumps, noise_mm, rng, smooth=0):
    """Each moment measured again. "The drill is back" is remembered within a layout, as the server does."""
    back, out = {}, []
    for r in rows:
        path = dumps / (r["name"] + ".npz")
        if not path.exists():
            continue
        view = dict(np.load(path))
        if noise_mm:
            view["depth"] = view["depth"] + rng.normal(0.0, noise_mm / 1000.0, view["depth"].shape).astype(np.float32)
        report = plane_sight.measure(view, smooth)
        seed = r["name"].split("_")[0]
        back[seed] = back.get(seed, False) or report["steps"]["tail_drill"]
        report["steps"]["tail_drill"] = bool(back[seed] and report["steps"]["tail_tight"])
        out.append(dict(r, said=bool(report["steps"][r["key"]]), measured=report["objects"]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="sight")
    ap.add_argument("--dumps", default="data/plane_sight")
    ap.add_argument("--noise", default="0")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--smooth", type=int, default=0, help="side of a median filter over the depth picture before measuring, e.g. 5")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(pathlib.Path("runs") / ("probe-%s.jsonl" % args.tag))]
    print("| Depth noise | " + " | ".join(k for k, _ in KINDS) + " | Wrong in all | Of those, said to hold when it does not |")
    print("|---|" + "---|" * (len(KINDS) + 2))
    for noise in [float(v) for v in args.noise.split(",")]:
        out = measured(rows, pathlib.Path(args.dumps), noise, np.random.default_rng(0), args.smooth)
        cells = []
        for _, pick in KINDS:
            some = [r for r in out if pick(r)]
            cells.append("%d of %d" % (sum(r["said"] == r["holds"] for r in some), len(some)))
        bad = [r for r in out if r["said"] != r["holds"]]
        print("| %s | %s | %d of %d | %d |" % ("none" if not noise else "%g mm" % noise, " | ".join(cells), len(bad), len(out),
                                               sum(r["said"] for r in bad)), flush=True)
        if args.show:
            for r in bad:
                o = r["measured"]
                print("    %s ended %s: truth %s, measured %s" % (r["name"], r["ended"], r["holds"], r["said"]))
                print("       body %s\n       wing %s\n       drill %s\n       screws %s" % (
                    o["body"], o["top_wing"], o["drill"], [(s["where"], s["top_mm"]) for s in o["screws"]]))
