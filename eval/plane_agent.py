"""What the agent did in a set of runs: which steps it gave to a program, which tools it used, how often it
stopped the policy, and whether it made the final tug check.

    python3 eval/plane_agent.py "runs/agent-51*.txt"

Reads the run files that run_plane_case.sh writes (score on the second line, then the agent's log).
"""
import glob, json, re, sys, collections
pat = sys.argv[1] if len(sys.argv) > 1 else "runs/agent-51*.txt"
steps = "body tail_screw tail_tight tail_drill wing wing_screw wing_tight wing_drill".split()
by_prog = collections.Counter(); starts = collections.Counter(); tools = collections.Counter()
runs = 0; tug = 0; stops = 0; done_claim = 0; secs = []; sims = []
per = []
for f in sorted(glob.glob(pat)):
    lines = open(f).read().split("\n")
    m = re.search(r"layout (\d+), (\d+) s", lines[0]); seed, wall = int(m.group(1)), int(m.group(2))
    score = json.loads(lines[1])
    runs += 1; secs.append(wall); sims.append(score.get("sim_seconds", 0))
    # Steps the agent gave to a program: its cap_do_step calls. (The server's own bookkeeping also says "program"
    # for a part that settled into its seat while a program moved the hand away, as happens after a LET GO pause.)
    prog = [m.group(1) for m in (re.search(r'CALL \d+\s+cap_do_step .*?"step": "(\w+)"', l) for l in lines) if m]
    for k in prog: by_prog[k] += 1
    for k, v in score.get("policy_starts", {}).items(): starts[k] += v
    calls = [re.match(r"CALL \d+\s+(\w+)", l).group(1) for l in lines if l.startswith("CALL")]
    for c in calls: tools[c] += 1
    t = "cap_tug_wing" in calls; tug += t
    s = calls.count("stop_wam"); stops += s
    per.append((seed, wall, score["success_at_rest"], prog, len(calls), s, t,
                [c for c in calls if c.startswith("cap_") or c in ("move_to_pose", "approach_object", "set_gripper", "move_home")]))
for p in per:
    print(p[0], f"{p[1]:5d} s", "ok " if p[2] else "NOT", f"calls {p[4]:3d}", f"stops {p[5]}", "tug" if p[6] else "   ", "program steps:", ",".join(p[3]) or "-", "| own tools:", " ".join(p[7]))
print("\nruns", runs, "| median wall", sorted(secs)[len(secs)//2], "s | mean wall", round(sum(secs)/len(secs)), "s | mean sim", round(sum(sims)/len(sims)), "s")
print("steps done by a program:", dict(by_prog), "total", sum(by_prog.values()))
print("policy starts per step:", {k: starts[k] for k in steps})
print("tool calls:", dict(tools.most_common()))
print("tug check done in", tug, "of", runs, "| stop_wam calls", stops)
