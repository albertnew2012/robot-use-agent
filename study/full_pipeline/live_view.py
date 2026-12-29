"""Live view of a run in a web page, laid out like the videos of make_run_video.py (runs/H1-g-t0-e17.mp4):
the table camera with the status below it, the agent's words, its tool calls, alerts, and the wrist camera or the
picture the agent was last shown.

    ./study/full_pipeline/helpers.sh start                   # 03a does this; the view is one of the helpers
    .venv/bin/python study/full_pipeline/live_view.py        # or by hand; then open http://127.0.0.1:8910
    VIEW_PORT=8911 ROBOT_PORT=8901 .venv/bin/python study/full_pipeline/live_view.py
                                                             # another address; only the robot server on port 8901

In VS Code: Ctrl+Shift+P, "Simple Browser: Show", and give it the address. The view then sits in an editor tab
next to the debugger.

How it works: it only reads files, all in runs/.
  - runs/<date>-<time>-<port>/<step>_<camera>.jpg   the pictures robot/robot_server.py saves every second step
  - runs/<date>-<time>-<port>/events.jsonl          its tool calls and events (MISSED, DROPPED, ...), with the time
  - runs/<name>.jsonl                               the agent's lines, as 03c_agent.py or run_case.sh writes them
It shows the run folder that was written to last, and the agent's file that was written to last since that run
began. It never asks the simulator for anything, so it cannot disturb a run or hang at a breakpoint.

What to expect: pictures are saved only while the arm moves. The view stands still when the arm does, and a robot
server that has just started shows nothing until its first motion. The pictures are 256 x 256, as the policy sees
them. Standard library only, any Python from 3.8 on.
"""
import base64
import json
import os
import pathlib
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNS = pathlib.Path(os.environ.get("RUNS_DIR", str(ROOT / "runs")))
VIEW_PORT = int(os.environ.get("VIEW_PORT", "8910"))
ROBOT_PORT = os.environ.get("ROBOT_PORT", "")  # empty: the run of any robot server
TITLE = os.environ.get("FILM_TITLE", "AGENT: QWEN 3.8 (local)")  # as in make_run_video.py
RUN = re.compile(r"^\d{8}-\d{6}-(\d+)$")  # the name robot_server.py gives a run folder: date, time, its port
FRAME = re.compile(r"^(\d+)_(\w+)\.jpg$")  # step and camera
HZ = 20  # control steps in one second of simulated time
MOVES = ("move_to_pose", "set_gripper", "approach_object", "move_home", "run_program", "run_saved_program")

# The numbers are those of make_run_video.py: a stage of 1280 x 720, the camera 720 wide, the text from x = 738.
PAGE = """<!doctype html><meta charset="utf-8"><title>robot live view</title>
<style>
body { margin: 0; background: rgb(28, 30, 33); overflow: hidden; }
#stage { position: absolute; width: 1280px; height: 720px; transform-origin: 0 0; background: rgb(28, 30, 33);
         color: rgb(235, 235, 235); font: 17px "DejaVu Sans", Verdana, sans-serif; overflow: hidden; }
#stage > * { position: absolute; }
#cam { left: 0; top: 0; width: 720px; height: 720px; background: rgb(20, 21, 23); }
#wait { left: 40px; top: 330px; width: 640px; text-align: center; color: rgb(150, 155, 160); }
#top, #bottom { left: 0; width: 720px; background: rgb(28, 30, 33); }
#top { top: 0; height: 30px; font-size: 14px; line-height: 30px; }
#bottom { top: 686px; height: 34px; line-height: 34px; }
#label { position: absolute; left: 12px; color: rgb(150, 155, 160); }
#shares { position: absolute; left: 328px; white-space: nowrap; }
#shares span { display: inline-block; }
#shares i { display: inline-block; width: 10px; height: 10px; margin-right: 5px; }
#status { position: absolute; left: 12px; font-weight: bold; }
#clock { position: absolute; left: 530px; white-space: pre; }
#title { left: 738px; top: 14px; font-weight: bold; color: rgb(118, 185, 0); }
#say { left: 738px; top: 44px; width: 524px; line-height: 22px; white-space: pre-wrap; overflow: hidden;
       display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 13; }
#rule { left: 738px; top: 338px; width: 524px; height: 1px; background: rgb(70, 74, 80); }
#calls { left: 738px; top: 346px; width: 524px; font-size: 14px; line-height: 20px; white-space: nowrap; }
#calls .alert { margin: 4px 0 0 -6px; padding-left: 6px; width: 530px; line-height: 26px; color: rgb(235, 235, 235); }
#side { left: 738px; top: 476px; width: 230px; height: 230px; object-fit: contain; object-position: left top; display: none; }
#caption { left: 980px; top: 476px; font-size: 14px; line-height: 18px; white-space: pre; color: rgb(150, 155, 160); }
.green { color: rgb(118, 185, 0); } .red { color: rgb(240, 110, 100); } .amber { color: rgb(245, 180, 60); }
.blue { color: rgb(90, 170, 255); } .grey { color: rgb(150, 155, 160); }
.good { background: rgb(30, 90, 40); } .paused { background: rgb(40, 70, 110); } .bad { background: rgb(110, 60, 20); }
</style>
<div id="stage">
  <img id="cam" src="/stream/main" alt="">
  <div id="wait"></div>
  <div id="top"><span id="label"></span><span id="shares">
    <span style="width: 112px"><i style="background: rgb(118, 185, 0)"></i><span id="policy"></span></span><span
          style="width: 136px"><i style="background: rgb(245, 180, 60)"></i><span id="programs"></span></span><span
          ><i style="background: rgb(150, 155, 160)"></i><span id="thinking"></span></span></span></div>
  <div id="bottom"><span id="status" class="grey"></span><span id="clock"></span></div>
  <div id="title"></div>
  <div id="say"></div>
  <div id="rule"></div>
  <div id="calls"></div>
  <img id="side" alt="">
  <div id="caption"></div>
</div>
<script>
const $ = id => document.getElementById(id);
function fit() {  // the stage keeps its 1280 x 720 and is scaled to the tab
  const k = Math.min(innerWidth / 1280, innerHeight / 720);
  $("stage").style.transform = "translate(" + (innerWidth - 1280 * k) / 2 + "px, 0) scale(" + k + ")";
}
addEventListener("resize", fit);
fit();
let lost = false, run = null, side = "", last = "";
async function tick() {
  let now;
  try {
    now = await (await fetch("/state")).text();
  } catch (e) { lost = true; return; }
  if (lost) return location.reload();  // the view was restarted: the pictures' streams have to be opened again
  if (now === last) return;
  last = now;
  const s = JSON.parse(now);
  if (run !== null && s.run !== run) return location.reload();  // a new run: its streams
  run = s.run;
  $("title").textContent = s.title;
  $("label").textContent = s.run;
  $("wait").textContent = s.cameras.length ? "" : s.info;
  $("status").textContent = s.status;
  $("status").className = s.status === "ROBOT MOVING" ? "green" : "grey";
  $("clock").textContent = "simulated " + s.seconds.toFixed(1).padStart(5) + " s";
  ["policy", "programs", "thinking"].forEach((name, i) => $(name).textContent = name.toUpperCase() + " " + s.shares[i] + "%");
  $("say").textContent = s.say;
  const calls = $("calls");
  calls.textContent = "";
  for (const [colour, text] of s.calls.concat(s.alert ? [["alert " + s.alert[0], s.alert[1]]] : [])) {
    const line = document.createElement("div");
    line.className = colour;
    line.textContent = text;
    calls.appendChild(line);
  }
  const want = s.side[0] === "shown" ? "/shown/" + s.side[1] : s.side[0] === "wrist" ? "/stream/side" : "";
  if (want !== side) {
    side = want;
    $("side").style.display = want ? "block" : "none";
    want ? $("side").src = want : $("side").removeAttribute("src");
  }
  $("caption").textContent = s.side[2].join("\\n");
}
setInterval(tick, 250);
tick();
</script>"""


def tail(path, at):
    """The whole lines a file has got since position `at`, and the new position."""
    try:
        with open(path, "rb") as f:
            f.seek(at)
            data = f.read()
    except OSError:
        return [], at
    end = data.rfind(b"\n") + 1
    return data[:end].splitlines(), at + end


def made(path):
    """When a file was made, in seconds. Linux keeps that time; Python's os.stat does not show it, `stat` does."""
    try:
        at = int(subprocess.run(["stat", "-c", "%W", str(path)], capture_output=True, text=True, timeout=2).stdout)
        if at > 0:
            return float(at)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    found = re.search(r"\d{8}-\d{6}", path.name)  # 03c puts the time into the name
    return time.mktime(time.strptime(found.group(), "%Y%m%d-%H%M%S")) if found else path.stat().st_mtime


class View:
    """What the page shows. One thread keeps it up to date, ten times a second, from the files of one run."""

    def __init__(self):
        self.run, self.frames, self.shown_id, self.looks = "", {}, 0, 0  # frames: camera -> (step, path)
        self._new_run()
        threading.Thread(target=self._loop, daemon=True).start()

    def _new_run(self):
        self.events, self.events_at = [], 0  # the robot server's events.jsonl, as far as it has been read
        self.alert, self.moved = None, 0.0  # the last alert; when the last picture was saved
        self._new_log(None)

    def _new_log(self, path):
        self.log, self.log_at = path, 0  # the agent's lines, as far as they have been read
        self.since = made(path) if path else 0.0  # when this agent began: the shares count from here
        self.say, self.calls, self.ended = "", [], False
        self.shown, self.shown_step, self.caption = None, -1, ()  # the picture the agent was last shown

    def _loop(self):
        while True:
            try:
                self._look()
            except OSError:  # a folder went away while it was read
                pass
            time.sleep(0.1)

    def _look(self):
        runs = [n for n in os.listdir(RUNS) if RUN.match(n) and ROBOT_PORT in ("", RUN.match(n).group(1))]
        # The folder that got a file last: a robot server that has just started (its folder is new) or the one that
        # moved last. Not the newest name: of two servers, that would show the later one also while the other moves.
        run = max(runs, key=lambda n: os.stat(RUNS / n).st_mtime) if runs else ""
        if run != self.run:
            self.run, self.frames = run, {}
            self._new_run()
        if not run:
            return
        frames = {}
        for name in os.listdir(RUNS / run):
            found = FRAME.match(name)
            if found and int(found.group(1)) > frames.get(found.group(2), (-1, None))[0]:
                frames[found.group(2)] = (int(found.group(1)), RUNS / run / name)
        if frames:
            self.moved = max(os.stat(path).st_mtime for _, path in frames.values())
        self.frames = frames
        lines, self.events_at = tail(RUNS / run / "events.jsonl", self.events_at)
        for line in lines:
            self._event(json.loads(line))
        self.looks += 1
        if self.looks % 10 == 1:  # once a second: which file the agent writes to
            began = time.mktime(time.strptime(run[:15], "%Y%m%d-%H%M%S"))
            logs = [(p.stat().st_mtime, p) for p in RUNS.glob("*.jsonl")]
            log = max([found for found in logs if found[0] >= began] or [(0, None)], key=lambda found: found[0])[1]
            if log != self.log:
                self._new_log(log)
        lines, self.log_at = tail(self.log, self.log_at) if self.log else ([], 0)
        for line in lines:
            try:
                self._agent(json.loads(line))
            except (ValueError, KeyError, TypeError):  # a line that is not the agent's
                pass

    def _event(self, e):
        self.events.append(e)
        text = e.get("event", "")
        if e.get("call") in ("stop_wam", "set_gripper", "move_to_pose"):  # the agent has acted on it
            self.alert = None
        elif text and (" ended: " not in text or text.startswith("policy") and not text.endswith("stopped")):
            self.alert = text  # what watch reports to the agent: MISSED, DROPPED, ..., or the policy out of time

    def _agent(self, e):
        """One line of Claude Code's stream-json, read as make_run_video.py reads it."""
        if e.get("type") == "result":
            self.ended = True
        content = (e.get("message") or {}).get("content")
        if e.get("type") not in ("assistant", "user") or not isinstance(content, list):
            return
        for c in content:
            if c["type"] == "text" and c["text"].strip() and e["type"] == "assistant":
                self.say = c["text"].replace("**", "").replace("`", "")
            elif c["type"] == "tool_use":
                name = c["name"].replace("mcp__robot__", "")
                self.calls.append((name, "%s(%s)" % (name, ", ".join("%s" % v for v in c["input"].values()))))
            elif c["type"] == "tool_result" and isinstance(c["content"], list):
                data = c["content"]
                pics = [p for p in data if p["type"] == "image"]
                if pics:
                    caption = " ".join(p["text"] for p in data[:data.index(pics[-1])] if p["type"] == "text")[-120:]
                    self.caption = (("Close-ups of what", "was found") if "close-ups" in caption else
                                    ("From above, with", "the names") if "from above" in caption else
                                    ("From above",) if caption.rstrip().endswith("birdview") else ("Wrist camera",))
                    source = pics[-1]["source"]
                    self.shown = (source.get("media_type", "image/jpeg"), base64.b64decode(source["data"]))
                    self.shown_id, self.shown_step = self.shown_id + 1, self.step()

    def step(self):
        return max([step for step, _ in self.frames.values()] or [0])

    def shares(self, now):
        """Per cent of the time in which the policy moved the robot, a program did, or the agent was thinking.
        As shares() of make_run_video.py, with the motion under way counted up to now, and from the start of the
        agent that runs now: 03c started again is a new agent on the same robot server and the same events.jsonl."""
        events = [e for e in self.events if e["t"] >= self.since]
        if not events:
            return [0, 0, 0]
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
        if policy_from:
            policy += now - policy_from
        total = max(now - events[0]["t"], policy + program, 1.0)
        return [round(100 * policy / total), round(100 * program / total), round(100 * max(0.0, 1 - (policy + program) / total))]

    def state(self):
        run, frames, step, now = self.run, self.frames, self.step(), time.time()
        moving = now - self.moved < 0.6
        if not run:
            info = "no run folder in %s yet: start the robot server (03a)" % RUNS
        elif not frames:
            info = "run %s: no picture yet. Pictures come with the first motion." % run
        else:
            info = "run %s, step %d, %.1f s of simulated time" % (run, step, step / HZ)
        status = ("ROBOT MOVING" if moving else "RUN ENDED" if self.ended else "THINKING" if self.log else
                  "WAITING FOR THE AGENT" if run else "NO RUN YET")
        calls = [("green" if name == "wam_act" else "red" if name == "stop_wam" else
                  "amber" if name in MOVES or name.startswith("cap_") else "blue", ("> " + text)[:64])
                 for name, text in self.calls[-4:]]
        alert = self.alert
        if alert and alert.startswith("the goal of this step holds"):  # not an alert: the step is done
            alert = ("good", "GOAL REACHED: the policy has been stopped")
        elif alert and alert.startswith(("LET GO", "SCREW DRIVEN")):  # the robot's own signals, which judge nothing
            alert = ("paused", alert.split(":")[0] + ": the policy has been paused")
        elif alert:
            alert = ("bad", "ALERT: " + alert[:58])
        if self.shown and step <= self.shown_step:  # until the arm moves again
            side = ("shown", self.shown_id, self.caption)
        else:
            side = ("wrist", 0, ("Wrist camera",)) if "wrist" in frames else ("none", 0, ())
        ended = self.ended and not moving and self.events
        return {"run": run, "cameras": sorted(frames), "step": step, "seconds": step / HZ, "info": info, "title": TITLE,
                "status": status, "say": "\n".join(p for p in self.say.split("\n") if p.strip()), "calls": calls,
                "alert": alert, "side": side, "shares": self.shares(self.events[-1]["t"] if ended else now)}

    def camera(self, name):
        """main: the table camera; side: the wrist camera; or a camera by its own name."""
        frames = self.frames
        if name == "main":
            name = "agentview" if "agentview" in frames else min([c for c in frames if c != "wrist"] or [""])
        return frames.get("wrist" if name == "side" else name)


view = None


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self._send("text/html; charset=utf-8", PAGE.encode())
        elif self.path == "/state":
            self._send("application/json", json.dumps(view.state()).encode())
        elif self.path.startswith("/shown/") and view.shown:
            self._send(*view.shown)
        elif self.path.startswith("/stream/"):
            self._stream(self.path.split("/", 2)[2])
        else:
            self.send_error(404)

    def _send(self, kind, data):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _stream(self, camera):
        """One camera as a stream of JPEGs that replace each other in the page's <img> (motion JPEG)."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        run, sent, when = view.run, None, 0.0
        try:
            self.wfile.write(b"--frame\r\n")
            while view.run == run:  # a new run: end here, the page opens its streams anew
                frame = view.camera(camera)
                # The same picture again every 2 s: writing is the only way to notice that the page was closed.
                if frame and (frame != sent or time.time() - when > 2):
                    try:
                        data = frame[1].read_bytes()
                    except OSError:
                        data = b""
                    if data.endswith(b"\xff\xd9"):  # a whole JPEG: the robot server may be in the middle of writing it
                        head = b"Content-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data)
                        self.wfile.write(head + data + b"\r\n--frame\r\n")
                        sent, when = frame, time.time()
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    view = View()
    print("live view on http://127.0.0.1:%d  (reads %s)" % (VIEW_PORT, RUNS), flush=True)
    ThreadingHTTPServer(("127.0.0.1", VIEW_PORT), Handler).serve_forever()
