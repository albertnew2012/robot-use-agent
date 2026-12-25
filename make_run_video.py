"""Turn an agent run into a video: table camera, the agent's words and tool calls, and the wrist view it looked at.

    .venv/bin/python make_run_video.py runs/agent-....jsonl runs/<robot run folder> out.mp4 ["closing line" ["EPISODE 1 / 8"]]

Robot motion plays at simulated real time. While the agent thinks with the robot still, the picture holds for
as long as the text takes to read, so the video is much shorter than the run.
"""
import base64
import io
import json
import os
import pathlib
import subprocess
import sys
import textwrap

from PIL import Image, ImageDraw, ImageFont, ImageOps

FPS, W, H, CAM, HZ = 10, 1280, 720, 720, 20
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf"
body, bold, small = (ImageFont.truetype(FONT % s, n) for s, n in (("", 17), ("-Bold", 17), ("", 14)))
BG, WHITE, GREY, GREEN = (28, 30, 33), (235, 235, 235), (150, 155, 160), (118, 185, 0)
BLUE, RED, AMBER = (90, 170, 255), (240, 110, 100), (245, 180, 60)
COLORS = {"wam_act": GREEN, "stop_wam": RED, "move_to_pose": AMBER, "set_gripper": AMBER, "approach_object": AMBER, "cap_pick_and_place": AMBER,
          "cap_set_aside": AMBER, "cap_open_drawer": AMBER, "cap_close_drawer": AMBER, "move_home": AMBER, "run_program": AMBER, "run_saved_program": AMBER}


def items(path):
    """Yield (kind, data) in order: say, call, result."""
    for line in open(path):
        e = json.loads(line)
        if e.get("type") not in ("assistant", "user") or not isinstance(e["message"].get("content"), list):
            continue
        for c in e["message"]["content"]:
            if c["type"] == "text" and c["text"].strip() and e["type"] == "assistant":
                yield "say", c["text"].replace("**", "").replace("`", "")
            elif c["type"] == "tool_use":
                yield "call", (c["name"].replace("mcp__robot__", ""), c["input"])
            elif c["type"] == "tool_result" and isinstance(c["content"], list):
                yield "result", c["content"]


def shares(run):
    """Seconds of real time in which the policy moved the robot, a program did, or the agent was thinking."""
    events = [json.loads(line) for line in open(run / "events.jsonl")]
    policy = program = 0.0
    policy_from = program_from = None
    for e in events:
        if e.get("call") == "wam_act":
            policy_from, program_from = e["t"], None
        elif e.get("call") and e["call"] != "stop_wam":
            program_from = e["t"]
        elif " ended" in e.get("event", ""):
            if e["event"].startswith("policy"):
                policy, policy_from = policy + e["t"] - (policy_from or e["t"]), None
            elif program_from:
                program, program_from = program + e["t"] - program_from, e["t"]
    total = max(events[-1]["t"] - events[0]["t"], policy + program, 1.0)
    return policy / total, program / total, max(0.0, 1 - (policy + program) / total)


def main():
    log, run, out = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
    closing = sys.argv[4] if len(sys.argv) > 4 else None
    label = sys.argv[5] if len(sys.argv) > 5 else None
    split = shares(run)
    shots = {int(f.name[:6]): f for f in sorted(run.glob("*_agentview.jpg"))}
    steps = sorted(shots)
    if len(steps) < 2:
        raise SystemExit("the robot never moved: no video")
    gap = steps[1] - steps[0]
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out],
        stdin=subprocess.PIPE)
    state = dict(step=0, cam=shots[steps[0]], wrist=None, shown=(), say="", calls=[], alert=None, status="THINKING")
    total = [0]

    def show(seconds):
        im = Image.new("RGB", (W, H), BG)
        im.paste(Image.open(state["cam"]).convert("RGB").resize((CAM, CAM), Image.LANCZOS), (0, 0))
        d = ImageDraw.Draw(im)
        d.rectangle([0, CAM - 34, CAM, CAM], fill=BG)
        d.text((12, CAM - 27), state["status"], font=bold, fill=GREEN if state["status"] == "ROBOT MOVING" else GREY)
        d.text((CAM - 190, CAM - 27), "simulated %5.1f s" % (state["step"] / HZ), font=body, fill=WHITE)
        d.rectangle([0, 0, CAM, 30], fill=BG)
        d.text((12, 6), label or "", font=bold, fill=GREEN)
        at = CAM - 392
        for name, share, colour in zip(("POLICY", "PROGRAMS", "THINKING"), split, (GREEN, AMBER, GREY)):
            d.rectangle([at, 10, at + 10, 20], fill=colour)
            d.text((at + 15, 7), "%s %d%%" % (name, round(100 * share)), font=small, fill=WHITE)
            at += 112 if name == "POLICY" else 136
        x, y = CAM + 18, 14
        d.text((x, y), os.environ.get("FILM_TITLE", "AGENT: QWEN 3.8 (local)"), font=bold, fill=GREEN)
        y += 30
        lines = [l for p in state["say"].split("\n") if p.strip() for l in textwrap.wrap(p, 58)]
        for l in lines[:12] + (["..."] if len(lines) > 12 else []):
            d.text((x, y), l, font=body, fill=WHITE)
            y += 22
        y = 338
        d.line([x, y, W - 18, y], fill=(70, 74, 80))
        y += 8
        for name, text in state["calls"][-4:]:
            d.text((x, y), ("> " + text)[:64], font=small, fill=COLORS.get(name, AMBER if name.startswith("cap_") else BLUE))
            y += 20
        if state["alert"]:
            good = state["alert"].startswith("the goal of this step holds")  # not an alert: the step is done
            # Runs without the scene description: the robot's own signals, which pause the policy and judge nothing.
            paused = state["alert"].split(":")[0] if state["alert"].startswith(("LET GO", "SCREW DRIVEN")) else None
            d.rectangle([x - 6, y + 4, W - 12, y + 30], fill=(30, 90, 40) if good else (40, 70, 110) if paused else (110, 60, 20))
            d.text((x, y + 9), "GOAL REACHED: the policy has been stopped" if good else paused + ": the policy has been paused" if paused
                   else "ALERT: " + state["alert"][:58], font=small, fill=WHITE)
        if state["wrist"]:
            im.paste(ImageOps.contain(state["wrist"], (230, 230), Image.LANCZOS), (x, H - 244))
            for i, l in enumerate(state["shown"]):
                d.text((x + 242, H - 244 + 18 * i), l, font=small, fill=GREY)
        n = max(1, round(seconds * FPS))
        enc.stdin.write(im.tobytes() * n)
        total[0] += n

    for kind, data in items(log):
        if kind == "say":
            state.update(say=data, status="THINKING")
            show(min(8.0, 1.5 + len(data) / 55))
        elif kind == "call":
            name, args = data
            state["calls"].append((name, "%s(%s)" % (name, ", ".join("%s" % v for v in args.values()))))
            state["status"] = "THINKING"
            show(0.6)
        else:
            text = " ".join(p.get("text", "") for p in data if p["type"] == "text")
            start = text.find("{")
            try:
                report = json.JSONDecoder().raw_decode(text[start:])[0] if start >= 0 else {}
            except ValueError:
                report = {}
            if "sim_time" in report:
                target = round(report["sim_time"] * HZ)
                alerts = {e["step"]: e["text"] for e in report.get("new_events", [])}
                for s in [s for s in steps if state["step"] < s <= target]:
                    hit = [t for k, t in alerts.items() if state["step"] < k <= s]
                    state.update(step=s, cam=shots[s], status="ROBOT MOVING")
                    side = run / ("%06d_wrist.jpg" % s)
                    if side.exists():
                        state.update(wrist=Image.open(side).convert("RGB"), shown=("Wrist camera",))
                    if hit:
                        state["alert"] = hit[-1]
                    show(gap / HZ)
                if alerts:  # an alert can fall after the last saved picture
                    state["alert"] = alerts[max(alerts)]
                state["status"] = "THINKING"
            pics = [p for p in data if p["type"] == "image"]
            if pics:
                raw = base64.b64decode(pics[-1]["source"]["data"])
                caption = " ".join(p["text"] for p in data[:data.index(pics[-1])] if p["type"] == "text")[-120:]
                shown = (("Close-ups of what", "was found") if "close-ups" in caption else
                         ("From above, with", "the names") if "from above" in caption else
                         ("From above",) if caption.rstrip().endswith("birdview") else ("Wrist camera",))
                state.update(wrist=Image.open(io.BytesIO(raw)).convert("RGB"), shown=shown)
                show(1.0)
            if state["calls"] and state["calls"][-1][0] in ("stop_wam", "set_gripper", "move_to_pose"):
                state["alert"] = None
    if closing:
        state.update(say=closing, status="RUN ENDED")
        show(6)
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg failed")
    print("%s: %.0f s" % (out, total[0] / FPS))


main()
