"""Owns the simulator. One thread does all stepping, so the policy and primitives never fight.

    python robot/robot_server.py --world mock
    python robot/robot_server.py --world libero --suite libero_goal --task-id 0
    OMNI_KIT_ACCEPT_EULA=YES ~/isaaclab-env/bin/python robot/robot_server.py --world plane --seed 3

Python 3.8 compatible and standard library only (apart from the world you load). Isaac Sim (--world plane) must own
the main thread, so there the simulator loop runs on it and the HTTP server gets a thread of its own.
"""
from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import os
import pathlib
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

import cap_programs
import cap_sandbox


class Robot:
    def __init__(self, make_world, hz, run_dir, oracle=True, record=True, curobo=False, own_thread=True):
        self.make_world, self.hz, self.oracle, self.record = make_world, hz, oracle, record
        self.use_curobo, self.arm_planner = curobo, None
        self.free_programs = False  # True: assembly steps may be done by program without the policy trying first
        self.drill_signal = False  # with oracle off: the drill itself reports a screw it has driven down
        self.guard = False  # with oracle on: pause a policy that shoves the rack, the stand or a part across the table
        self.force_guard = 0.0  # newtons of sideways push on the hand: travelling 3 cm under more than this pauses the policy (0: off)
        self.commands = queue.Queue()
        self.changed = threading.Condition()
        self.job = None  # the current or most recent motion
        self.events = []  # things worth waking the agent for
        self.policy_tried = False
        self.arm_planner = None
        self.seen = 0  # how many of them the agent has been told about
        self.success_now = self.success_ever = False
        self.progress, self.credit, self.tries = {}, {}, {}  # stages of an assembly: which hold, who reached them, policy starts
        self.steps = 0
        self.run_dir = run_dir
        self.ready = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True) if own_thread else threading.current_thread()
        if own_thread:
            self.thread.start()

    def run_here(self):
        """The simulator loop on the calling thread, for a simulator that insists on the main thread."""
        self._run()

    # ---- everything below _run happens on the simulator thread ----
    def _run(self):
        try:
            self.world = self.make_world()
            if self.use_curobo:
                import arm_planner

                self.arm_planner = arm_planner.ArmPlanner(self.world)
            self.policy = None
        except Exception as e:
            self.error = repr(e)
            self.ready.set()
            raise
        self.ready.set()
        self.grip = -1.0
        while True:
            start = time.time()
            running = self.job is not None and self.job["state"] == "running"
            try:
                fn, reply = self.commands.get(block=not running)
                try:
                    reply.put((True, fn()))
                except Exception as e:
                    reply.put((False, repr(e)))
                continue
            except queue.Empty:
                pass
            try:
                self._tick()
            except Exception as e:
                self._finish("error: " + repr(e))
            time.sleep(max(0.0, 1.0 / self.hz - (time.time() - start)))

    def _tick(self):
        job, world = self.job, self.world
        if job["kind"] == "path":  # a planned path, one posture per control step
            path, now = job["path"], world.joints()
            job["at"] = min(job.get("at", -1) + 1, len(path) - 1)
            job["lead"] = path[job["at"]]
            job["late"] = job.get("late", 0) + (job["at"] == len(path) - 1)
            if job["at"] == len(path) - 1 and (np.abs(path[-1] - now).max() < 0.01 or job["late"] > 15):
                return self._finish("reached" if np.abs(path[-1] - now).max() < 0.05 else "blocked")
            if np.abs(job["lead"] - now).max() > 0.35:  # far behind: it pushes against something
                return self._finish("blocked")
            action = np.append(np.zeros(6), self.grip)
        elif job["kind"] == "joints":
            goal, now = np.array(job["joints"]), world.joints()
            # "within": how near is near enough. The simulator stands still between motions, so an arm that is let
            # off 0.02 rad short stays there: 7 to 9 mm at the hand, enough to put the policy off (seen on its
            # first step after the arm had swung aside and back). Going home asks for 0.003 rad, and takes what it
            # gets once the arm has come to rest.
            off = np.abs(goal - now).max()
            job["calm"] = job.get("calm", 0) + 1 if "was" in job and np.abs(now - job["was"]).max() < 2e-4 else 0
            job["was"] = now
            if off < job.get("within", 0.02) or (off < 0.02 and job["calm"] >= 10):
                return self._finish("reached")
            # Lead the arm by a bounded amount, so that it moves at up to about 1 rad/s.
            job["lead"] = job.get("lead", now) + np.clip(goal - job.get("lead", now), -0.05, 0.05)
            action = np.append(np.zeros(6), self.grip)
        elif job["kind"] == "policy":
            action = np.asarray(self.policy.action(job["prompt"]), dtype=float)
        else:
            action = np.zeros(7)
            if job["kind"] == "move":
                error = np.array(job["target"]) - world.observe()["eef_position"]
                turn = world.turn_to(job["quat"]) if "quat" in job else np.zeros(3)
                if np.linalg.norm(error) < job.get("within", 0.01) and np.linalg.norm(turn) < job.get("turned", 0.05):
                    return self._finish("reached")
                speed = job.get("speed", 1.0)
                action[:3] = np.clip(error / world.pos_scale, -speed, speed)
                action[3:6] = np.clip(turn / world.rot_scale, -1, 1)
                # Pushing against something: no progress for a second. Waiting longer changes nothing.
                left = np.linalg.norm(error) + 0.2 * np.linalg.norm(turn)
                job["best"], job["since"] = (left, 0) if left < job.get("best", 9) - 0.003 else (job["best"], job["since"] + 1)
                if job["since"] >= self.hz:
                    return self._finish("blocked")
            action[6] = job.get("grip", self.grip)
        if job["kind"] in ("joints", "path"):
            world.step_joints(job["lead"])
        else:
            world.step(action)
        self.grip = float(action[6])
        self.steps += 1
        job["steps"] += 1
        self._monitor(job)
        if self.record and self.steps % 2 == 0:
            for name, frame in world.render().items():
                Image.fromarray(frame).save(self.run_dir / ("%06d_%s.jpg" % (self.steps, name)))
        if self.record and self.steps % 5 == 0 and hasattr(world, "trace"):  # for looking at a run afterwards
            with open(self.run_dir / "trace.jsonl", "a") as f:
                f.write(json.dumps(dict(step=self.steps, kind=job["kind"], action=[round(float(v), 3) for v in action], **world.trace())) + "\n")
        if job["steps"] >= job["max_steps"]:
            self._finish("finished" if job["kind"] == "gripper" else "timeout")

    def _monitor(self, job):
        obs = self.world.observe()
        success = self.world.success()
        self.success_now = success
        self.success_ever = self.success_ever or success
        job["history"].append(obs["eef_position"] + [obs["gripper_width"]])
        if hasattr(self.world, "progress") and self.steps % 4 == 0:
            self._stages(job)
        if job["kind"] != "policy":
            return
        h = job["history"]
        if len(h) == h.maxlen and "stalled" not in job["flags"]:
            if np.ptp(np.array(h), axis=0).max() < 0.008:
                job["flags"].add("stalled")
                self._event("stalled: the arm has not moved for 3 s")
        closed = self.grip > 0
        empty = closed and obs["gripper_width"] < self.world.empty_width
        job["empty_steps"] = job["empty_steps"] + 1 if empty else 0
        # Fingers need about 10 steps to close, so 20 closed steps that are not empty mean a real hold.
        job["held_steps"] = 0 if not closed else job["held_steps"] + (not empty)
        if job["empty_steps"] == 10:
            if job["held_steps"] >= 20:
                self._event("DROPPED: the gripper was holding something and is now closed on nothing")
            else:
                self._event("MISSED: the gripper closed on nothing")
        if self.oracle and self.guard and hasattr(self.world, "progress") and self.steps % 4 == 0:
            # A guard against a policy that shoves things about: the rack, the stand and the wheel base are never
            # carried, and the body and the top wing only in the gripper. (GR00T pushed the screw rack 23 cm, up
            # against the robot, and the body 30 cm to the table's edge, where no program reaches them; the small
            # policy never moved the rack more than 1.2 cm.) Read from the simulator, like the description.
            held, rest = self.world.held(), job.setdefault("rest", {})
            for name, limit in (("screw_rack", 0.03), ("drill_stand", 0.03), ("wheel_base", 0.045), ("body", 0.05), ("top_wing", 0.05)):
                here = np.array(self.world.pose(name)[0][:2])
                if name == held:
                    rest[name] = None  # carried: where it is let go is where it rests next
                elif rest.get(name) is None:
                    rest[name] = here
                elif np.linalg.norm(here - rest[name]) > limit:
                    self._event("PUSHED: the policy has moved the %s %d cm without holding it: the policy has been paused"
                                % (name.replace("_", " "), round(100 * float(np.linalg.norm(here - rest[name])))))
                    return self._finish("pushed")
        if self.force_guard and getattr(self.world, "feel", False):
            # The same guard from what the arm itself feels, for runs without the simulator. Force alone does not
            # tell: setting the drill into its stand presses sideways with up to 7 N, shoving the screw rack with
            # 3 to 5. What tells is the hand travelling while it presses: 3 cm sideways at a steady height, low
            # over the table, with the push never letting up. In 62 ordinary tries the most was 1.8 cm. (Higher
            # up it is not counted: a screw carried in a skewed grip also reads a few newtons, all the way.)
            push, here = self.world.push(), np.array(obs["eef_position"])
            if push <= self.force_guard or here[2] > 0.15:
                job.pop("pushed_from", None)
            else:
                if "pushed_from" not in job or abs(here[2] - job["pushed_from"][2]) > 0.02:
                    job["pushed_from"] = here  # rising or sinking: lifting something out, not shoving
                if np.linalg.norm(here[:2] - job["pushed_from"][:2]) > 0.03:
                    self._event("PUSHING: the hand has shoved something 3 cm across the table (it felt %d N sideways all the way): "
                                "the policy has been paused" % round(push))
                    return self._finish("pushing")
        if not self.oracle and hasattr(self.world, "progress"):
            # Without the simulator's description nobody tells the agent that a goal holds. What the robot's own
            # body knows is that the fingers held something and have opened: the policy is paused there, for the
            # agent to look. It happens after a part was put in place and after one was let go anywhere else.
            job["had"] = job.get("had", False) or job["held_steps"] >= 20
            job["open_steps"] = job.get("open_steps", 0) + 1 if (job["had"] and not closed) else 0
            if job["open_steps"] == 12:
                self._event("LET GO: the gripper held something and has opened: the policy has been paused. Look at what it did")
                self._finish("let go")

    def _stages(self, job):
        """An assembly in stages: note who brought each stage to its goal, and wake the agent when the stage that
        the policy is working on is reached. This reads the simulator's own state."""
        now = self.world.progress()
        who = "policy" if job["kind"] == "policy" else "program"
        for key, holds in now.items():
            if holds and not self.progress.get(key):
                self.credit[key] = who
                self._log({"stage_done": key, "by": who})
                if job["kind"] == "policy" and job.get("stage") == key:
                    job["goal_at"] = self.steps
            elif self.progress.get(key) and not holds:
                self._log({"stage_undone": key, "during": who})
        self.progress = now
        # The policy is not stopped the moment the goal holds: it still has to let go and back off. Then the agent
        # is woken (not when it has only pictures to go by).
        at = job.get("goal_at")
        if at is not None and not job.get("told") and now.get(job.get("stage")):
            holds_on = str(job.get("stage")).endswith("_tight")  # after tightening the drill stays in the hand
            if (self.world.grip < 0 and self.steps - at >= 12) or self.steps - at >= (20 if holds_on else 80):
                job["told"] = True
                if not self.oracle and self.drill_signal and holds_on:
                    # What a power screwdriver knows by itself: it has driven a screw down.
                    self._event("SCREW DRIVEN: the drill felt a screw go down: the policy has been paused, the drill is still in the hand")
                    self._finish("screw driven")
                if self.oracle:
                    # The policy is stopped here, by the server. Left to the agent, it ran on for the ten seconds
                    # and more that the language model takes to answer, and in that time took further screws out
                    # of the rack and knocked the drill over. (The test without an agent stops it the same way.)
                    self._event("the goal of this step holds%s: the policy has been stopped. Check, then go on"
                                % ("" if holds_on else " and the hand has let go"))
                    self._finish("goal reached")

    def _event(self, text):
        with self.changed:
            self.events.append({"step": self.steps, "text": text})
            self._log({"event": text})
            self.changed.notify_all()

    def _finish(self, reason):
        job = self.job
        if not job or job["state"] != "running":
            return
        job.update(state="ended", reason=reason)
        text = "%s %d ended: %s" % (job["kind"], job["id"], reason)
        # Only endings the agent did not cause (or already gets as a return value) wake watch.
        if job["kind"] == "policy" and (reason == "timeout" or reason.startswith("error")):
            self._event(text)
        else:
            with self.changed:
                self._log({"event": text})
                self.changed.notify_all()

    def _start(self, kind, seconds, **extra):
        self._finish("preempted by " + kind)
        number = self.job["id"] + 1 if self.job else 1
        self.job = dict(
            id=number, kind=kind, state="running", reason=None, steps=0,
            max_steps=max(1, int(seconds * self.hz)), history=collections.deque(maxlen=int(3 * self.hz)),
            flags=set(), empty_steps=0, held_steps=0, **extra
        )
        return number

    def close(self):
        """Free the simulator, for scripts that run several cases."""
        truth = getattr(self.world, "truth", self.world)
        self._on_sim(truth.env.close)

    def _on_sim(self, fn):
        if threading.current_thread() is self.thread:  # already there: waiting for ourselves would never end
            return fn()
        reply = queue.Queue()
        self.commands.put((fn, reply))
        ok, value = reply.get()
        if not ok:
            raise RuntimeError(value)
        return value

    def _log(self, record):
        with open(self.run_dir / "events.jsonl", "a") as f:
            f.write(json.dumps(dict(record, t=round(time.time(), 2), step=self.steps)) + "\n")

    # ---- called from HTTP threads ----
    def status(self):
        def read():
            job = self.job
            motion = None
            if job:
                motion = {k: job.get(k) for k in ("id", "kind", "state", "reason", "prompt", "target")}
                motion["seconds_run"] = round(job["steps"] / self.hz, 1)
            return dict(self.world.observe(), motion=motion, sim_time=round(self.steps / self.hz, 1))

        return self._on_sim(read)

    def task(self):
        how = "cameras: use look_for" if hasattr(self.world, "marked") else "simulator ground truth"
        if not self.oracle and hasattr(self.world, "progress"):
            return {"task": self.world.task, "scene_description": "off: you have the pictures, the gripper and the alerts"}
        return {"task": self.world.task, "object_localisation": how if self.oracle else "off"}

    def images(self):
        def read():
            out = {}
            for name, frame in self.world.render().items():
                buf = io.BytesIO()
                Image.fromarray(frame).save(buf, "PNG")
                out[name] = base64.b64encode(buf.getvalue()).decode()
            return out

        return self._on_sim(read)

    def locate(self, name):
        if not self.oracle:
            return {"error": "object localisation is switched off for this run"}

        def read():
            pos, names = self.world.locate(name)
            if pos is None:  # accept a shorter name when only one object fits it
                fits = [n for n in names if name.lower().strip().replace(" ", "_") in n]
                fits = [n for n in fits if not n.endswith(("_region", "_side"))] or fits
                if len(fits) == 1:
                    return {"name": fits[0], "position": self.world.locate(fits[0])[0]}
                return {"error": "no single object has that name", "known_objects": names}
            if name not in names:  # a nickname: answer with the real name
                real = min((n for n in names if n in self.objects()), key=lambda n: np.linalg.norm(self.world.position(n) - pos), default=name)
                return {"name": real, "position": pos}
            return {"name": name, "position": pos}

        return self._on_sim(read)

    def wam_act(self, prompt, max_seconds=30.0):
        known = getattr(self.world, "sentences", None)
        if known and str(prompt).strip().lower().rstrip(".") not in known:
            return {"error": "the policy does not know this sentence; it was trained on these, word for word", "sentences": known}

        def start():
            if self.policy is None:
                self.policy = self.world.make_policy()
            self.policy.reset()
            self.policy_tried = True
            self.seen = len(self.events)  # alerts about an earlier motion are not news about this one
            stage = getattr(self.world, "stage_of", lambda p: None)(str(prompt))
            if stage:
                self.tries[stage] = self.tries.get(stage, 0) + 1
            return self._start("policy", min(float(max_seconds), 90.0), prompt=str(prompt), stage=stage)

        return {"started": self._on_sim(start), "note": "running in the background; use watch"}

    def stop_wam(self):
        def stop():
            if self.job and self.job["kind"] == "policy" and self.job["state"] == "running":
                self._finish("stopped")
                return True
            return False

        stopped = self._on_sim(stop)
        with self.changed:
            new, self.seen = self.events[self.seen:], len(self.events)
        return dict(stopped=stopped, new_events=new, **self.status())

    def watch(self, seconds=5.0):
        """Block until something happens or the time is up, then report."""
        with self.changed:
            seen = self.seen
            running = self.job is not None and self.job["state"] == "running"
            if running and len(self.events) == seen:
                self.changed.wait(timeout=min(max(float(seconds), 0.0), 20.0))
            new, self.seen = self.events[seen:], len(self.events)
        return dict(new_events=new, **self.status())

    def _primitive(self, kind, seconds, **extra):
        number = self._on_sim(lambda: self._start(kind, seconds, **extra))
        with self.changed:
            while self.job["id"] == number and self.job["state"] == "running":
                self.changed.wait(timeout=0.5)
        return self.status()

    def move_to_pose(self, x, y, z):
        target = np.array([x, y, z], dtype=float)
        if not np.all(np.isfinite(target)) or np.any(target < self.world.low) or np.any(target > self.world.high):
            return {"error": "target outside workspace", "low": self.world.low.tolist(), "high": self.world.high.tolist()}
        far = np.linalg.norm(target - np.array(self.status()["eef_position"])) > 0.08
        held = getattr(self.world, "hold", None)
        if far and self.travel(target, held=held[0] if held else None):
            pass  # then only the last millimetres are left
        return self._primitive("move", 15.0, target=target.tolist())

    def move_to_joints(self, joints):
        """Seven joint angles in radians, by a planned path if there is a planner."""
        if self.world.start_joints is None or len(joints) != 7:
            return {"error": "give the seven joint angles of the arm, in radians"}
        goal = np.array(joints, dtype=float)
        if not self.travel(joints=goal):
            self._primitive("joints", 10.0, joints=goal.tolist())
        return dict(self.status(), joints=self._on_sim(self.world.joints).round(3).tolist())

    def sight(self, dump=""):
        """The airplane as the depth camera above the table measures it (robot/plane_sight.py): no simulator state.
        The arm first goes home and swings aside (to the other side as well if it still reaches into the picture
        of the table), and comes back afterwards; what the gripper holds goes along and is
        not seen. dump: also save the camera's data to this file (for tests)."""
        if not hasattr(self.world, "top_view") or "birdview" not in self.world.cams:
            return {"error": "not available in this world"}
        import plane_sight

        self.home()
        home = np.array(self.world.start_joints, dtype=float)
        aside = home.copy()
        aside[0] = home[0] + 1.5
        self._primitive("joints", 6.0, joints=aside.tolist())
        self._primitive("wait", 0.3)  # a few frames, so that the camera's picture is of the arm at rest
        view = self._on_sim(self.world.top_view)
        # Swung aside the arm normally stands clear of the part of the table that is looked at. Where it does reach
        # into it (holding something long, say), a second look with the arm on the other side, for those pixels.
        xyz = plane_sight.points(view)
        (x0, x1), (y0, y1) = plane_sight.TABLE
        hidden = (xyz[..., 2] > 0.20) & (xyz[..., 0] > x0) & (xyz[..., 0] < x1) & (xyz[..., 1] > y0) & (xyz[..., 1] < y1)
        if int(hidden.sum()) > 100:
            other = home.copy()
            other[0] = home[0] - 1.5
            self._primitive("joints", 8.0, joints=other.tolist())
            self._primitive("wait", 0.3)
            second = self._on_sim(self.world.top_view)
            view["rgb"] = np.where(hidden[..., None], second["rgb"], view["rgb"])
            view["depth"] = np.where(hidden, second["depth"], view["depth"])
        if dump:
            np.savez_compressed(dump, **view)
        report = plane_sight.measure(view)
        report["gripper"] = "holds something" if 0.004 < self.status()["gripper_width"] < 0.075 else "empty"
        # "The drill is back" after the tail screw stays true when the drill is taken out again for the wing screw:
        # it is noted once it has been seen, as the simulator's own check does.
        self.drill_seen_back = getattr(self, "drill_seen_back", False) or report["steps"]["tail_drill"]
        report["steps"]["tail_drill"] = bool(self.drill_seen_back and report["steps"]["tail_tight"])
        # The four screws are alike. So that the programs can be told which one to handle, each measured screw gets
        # the name of the simulator's screw that is there: a handle, not something the camera could know.
        import plane_parts as P
        from plane_world import rotate

        def ends():
            return {n: [np.array(self.world.pose(n)[0]) + rotate(self.world.pose(n)[1], [0, 0, h]) for h in (0.0, 0.04, 0.075)] for n in P.SCREWS}

        true = self._on_sim(ends)
        free = set(true)
        for screw in report["objects"]["screws"]:
            far = {n: min(float(np.linalg.norm(p[:2] - np.array(screw["position"]))) for p in true[n]) for n in free}
            if far and min(far.values()) < 0.03:
                screw["name"] = min(far, key=far.get)
                free.discard(screw["name"])
        self._primitive("joints", 6.0, joints=home.tolist(), within=0.0005)
        return report

    def scene(self):
        if not self.oracle:
            return {"error": "object localisation is switched off for this run"}
        if not hasattr(self.world, "describe"):
            return {"error": "not available in this world; use locate"}
        return self._on_sim(self.world.describe)

    def places(self):
        """For runs without the scene description: the parts by name with their place on the table to the centimetre,
        as a detector on the camera above would give them. No heights and nothing about what is in what: the
        programs need the names, and the agent is to judge the assembly from the pictures."""
        if not hasattr(self.world, "progress"):
            return {"error": "not available in this world"}
        import plane_parts as P

        def read():
            names = ("wheel_base", "body", "top_wing") + P.SCREWS + ("drill", "screw_rack", "drill_stand")
            return {name: [round(float(v), 2) for v in self.world.pose(name)[0][:2]] for name in names}

        return {"seen_from_above": self._on_sim(read)}

    def look(self, things):
        """Camera mode: find things by description, and give each a name to refer to it by."""
        if not hasattr(self.world, "marked"):
            return {"error": "not needed: objects are already known by name, see scene"}
        words = [str(t).lower().strip().replace("_", " ") for t in things]
        if any("drawer" in w or "cabinet" in w for w in words):  # drawers are known by their handles
            words = [w for w in words if "drawer" not in w] + ["drawer handle"]
        self._on_sim(lambda: self.world.look(words))
        unknown = "nothing goes by this word; it may be among the objects under another name"
        found = {w: ["%s (%d%% sure)" % (n, round(100 * s)) for s, n in sorted(
            ((t["labels"].get(w, 0), n) for n, t in self.world.things.items()), reverse=True) if s > 0.35] or unknown
            for w in words}
        return dict(found=found, **self.scene())

    def marked(self):
        if not getattr(self.world, "pictures", None):
            return {}
        out = {}
        for title, camera in (("from the front", "agentview"), ("from above", "birdview")):
            buf = io.BytesIO()
            Image.fromarray(self._on_sim(lambda: self.world.marked(camera))).save(buf, "PNG")
            out[title] = base64.b64encode(buf.getvalue()).decode()
        return out

    def close_ups(self):
        sheet = self._on_sim(self.world.close_ups) if hasattr(self.world, "close_ups") else None
        if sheet is None:
            return {}
        buf = io.BytesIO()
        Image.fromarray(sheet).save(buf, "PNG")
        return {"picture": base64.b64encode(buf.getvalue()).decode()}

    def clear_view(self):
        """Swing the arm aside, take the pictures, and come back."""
        if not hasattr(self.world, "marked"):
            return {"error": "not needed: places are already known by name, see scene"}
        self.home()
        aside = self.world.start_joints + np.array([1.1, -0.3, 0, 0, 0, 0, 0])
        self._primitive("joints", 10.0, joints=aside.tolist())
        self._on_sim(self.world.look)
        report = self.scene()
        pictures = self.marked()
        self.home()
        return dict(report, pictures=pictures)

    def mark_place(self, name, x, y):
        if not hasattr(self.world, "mark_place"):
            return {"error": "not needed: places are already known by name, see scene"}
        return self._on_sim(lambda: self.world.mark_place(name, float(x), float(y)))

    def travel(self, position=None, quat=None, joints=None, ignore=(), held=None):
        """Take a planned path around everything that is known. False if there is no planner or no path."""
        if self.arm_planner is None:
            return False

        def plan():
            hand = quat if quat is not None or joints is not None else self.world.hand_quat()
            return self.arm_planner.plan(position, hand, joints, ignore, held)

        path, note = self._on_sim(plan)
        self._log({"plan": "ok" if path is not None else "none", "note": note, "steps": 0 if path is None else len(path),
                   "ignore": list(ignore), "held": held})
        if path is None:
            return False
        return self._primitive("path", len(path) / self.hz + 3.0, path=path)["motion"]["reason"] == "reached"

    def home(self):
        """Bring the arm back to its starting posture, joint by joint. Whatever it holds stays held."""
        if self.world.start_joints is None:
            return self.move_to_pose(*self.world.start_position)
        if self.arm_planner is not None:
            x, y, z = self.status()["eef_position"]
            if z < self.world.table_height() + 0.12:  # out from between things first
                self._primitive("move", 2.0, target=[x, y, z + 0.08])
            held = getattr(self.world, "hold", None)
            if self.travel(joints=self.world.start_joints, held=held[0] if held else None):
                return self.status()
        x, y, z = self.status()["eef_position"]
        self._primitive("move", 4.0, target=[x, y, max(z, float(self.world.start_position[2]))])  # up first
        return self._primitive("joints", 10.0, joints=self.world.start_joints.tolist(), within=0.0005)

    def approach(self, name):
        """Open, go to travel height, straighten the gripper and stop above an object. A drawer is approached from
        the front, at its handle."""
        if hasattr(self.world, "drawers") and cap_programs._drawer(self, name)[0]:
            return cap_programs.face_drawer(self, name)
        found = self.locate(name)
        if "error" in found:
            return found
        height = self.world.start_position[2]
        self.set_gripper(False)
        here = self.status()["eef_position"]
        quat = self.world.start_quat
        x, y, z = found["position"]
        if not self.travel([x, y, float(height)], quat):
            self._primitive("move", 15.0, target=[here[0], here[1], float(height)], quat=quat)
        x, y, z = self.locate(found["name"])["position"]  # again: it may have been settling
        report = self._primitive("move", 15.0, target=[x, y, float(height)], quat=quat)
        return dict(above=found["name"], object_position=[x, y, z], **report)

    def pick_and_place(self, name, target):
        if not hasattr(self.world, "grasp_plans"):
            return {"error": "not available in this world"}
        return cap_programs.pick_and_place(self, name, target)

    def objects(self):
        return self._on_sim(self.world.names)

    def lean_degrees(self, name):
        return round(float(np.degrees(self._on_sim(lambda: self.world.lean(name))[1])))

    def stand_up(self, name):
        if not hasattr(self.world, "grasp_plans"):
            return {"error": "not available in this world"}
        return cap_programs.stand_up(self, name)

    def open_drawer(self, name):
        if not hasattr(self.world, "drawers"):
            return {"error": "not available in this world"}
        return cap_programs.open_drawer(self, name)

    def close_drawer(self, name):
        if not hasattr(self.world, "drawers"):
            return {"error": "not available in this world"}
        return cap_programs.close_drawer(self, name)

    def run_program(self, code, thing="", target="", save_as="", purpose=""):
        if not hasattr(self.world, "grasp_plans"):
            return {"error": "not available in this world"}
        return cap_sandbox.run(self, code, thing, target, save_as, purpose)

    def run_saved(self, name, thing="", target=""):
        return cap_sandbox.run_saved(self, name, thing, target)

    def saved_programs(self):
        return cap_sandbox.saved()

    def plane_program(self, name, thing=""):
        """An assembly step of robot/plane_programs.py by its key, or one of the repairs there."""
        import plane_programs as pp

        # A policy that wandered off can leave the arm stretched out at the table's edge, and from there moves in a
        # straight line go astray (seen: a hand that ended behind the robot). Programs start from a sane posture.
        here = self.status()["eef_position"]
        if not (0.20 < here[0] < 0.66 and abs(here[1]) < 0.36 and here[2] < 0.42):
            self.home()
        mover = pp.ServerMover(self)
        if thing == "held":  # "what the gripper holds", for an agent that cannot tell the four screws apart
            thing = mover.held() or ""
            if not thing:
                return dict(self.status(), note="the gripper holds nothing")
        if name in pp.PROGRAMS:
            if self.tries.get(name, 0) < 2 and not self.free_programs:
                return {"error": "the policy has tried this step %d time(s); a program does a step only after two tries" % self.tries.get(name, 0)}
            note = pp.finish(mover, name)  # from wherever things stand: what is held is used or put away first
        elif name in pp.REPAIRS:
            note = pp.REPAIRS[name](mover, thing)
        else:
            return {"error": "unknown program", "programs": sorted(pp.PROGRAMS) + sorted(pp.REPAIRS)}
        if not self.oracle:
            # Pictures only: no description of the scene, and the tug says what the hand felt, not what came up.
            if isinstance(note, dict) and "lifted_g" in note:
                note = {"felt": "the hand lifted about %d g" % note["lifted_g"]}
            return dict(self.status(), note=note)
        return dict(self.status(), note=note, scene=self.scene())

    def tidy(self):  # for tests, not the agent: what a person at the table would set right by hand
        if not hasattr(self.world, "untidy") or not self._on_sim(self.world.untidy):
            return {"tidied": []}
        here = self.status()["eef_position"]
        if here[2] < 0.27:
            self._primitive("gripper", 0.4, grip=-1.0)
            self._primitive("move", 5.0, target=[here[0], here[1], 0.30])
        things = self._on_sim(self.world.tidy)
        self._primitive("gripper", 0.5, grip=-1.0)
        return {"tidied": things}

    def set_gripper(self, closed):
        if not closed and hasattr(self.world, "detach"):
            self._on_sim(self.world.detach)
        return self._primitive("gripper", 1.0, grip=1.0 if closed else -1.0)

    def reset(self, seed, run=None):  # for you, not the agent: a new episode in the same simulator
        """Start over with another layout, and forget everything about the episode before."""
        if not hasattr(self.world, "reset"):
            return {"error": "this world cannot be reset; start the server again"}

        def fresh():
            self._finish("reset")
            self.world.reset(int(seed))
            if self.policy is not None:
                self.policy.reset()
            self.job, self.events, self.seen, self.policy_tried = None, [], 0, False
            self.success_now = self.success_ever = False
            self.progress, self.credit, self.tries, self.steps, self.grip = {}, {}, {}, 0, -1.0
            self.drill_seen_back = False
            if run:
                self.run_dir = pathlib.Path("runs") / run
                self.run_dir.mkdir(parents=True, exist_ok=True)
            return {"seed": int(seed), "log": str(self.run_dir)}

        return self._on_sim(fresh)

    def policy_state(self):  # for you, not the agent: the numbers the policy is given besides its pictures
        return {"state": [float(v) for v in self._on_sim(self.world.state)], "joints": [float(v) for v in self._on_sim(self.world.joints)]}

    def disturb(self, name, **how):  # for you, not the agent: nudge an object mid-run (plane: or put it somewhere)
        return {"moved": self._on_sim(lambda: self.world.disturb(name, **how))}


# Programs repair what the policy got wrong, so it has to have tried first.
PROGRAMS = {"pick_and_place", "stand_up", "open_drawer", "close_drawer", "run_program", "run_saved", "plane_program"}
AGENT_METHODS = {"task", "status", "images", "close_ups", "locate", "wam_act", "stop_wam", "watch", "move_to_pose", "move_to_joints", "set_gripper",
                 "home", "scene", "places", "sight", "approach", "look", "marked", "mark_place", "clear_view", "pick_and_place", "stand_up",
                 "open_drawer", "close_drawer", "run_program", "run_saved", "saved_programs", "plane_program"}


def serve(robot, port):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # ground truth for scoring a run; deliberately not an agent tool
            if self.path != "/eval":
                return self._send(404, {})
            rest = getattr(robot.world, "at_rest", robot.world.success)
            self._send(200, {"success_now": robot.success_now, "success_ever": robot.success_ever,
                             "success_at_rest": bool(robot._on_sim(rest)), "stages": robot.progress,
                             "stage_by": robot.credit, "policy_starts": robot.tries,
                             "sim_seconds": round(robot.steps / robot.hz, 1), "log": str(robot.run_dir)})

        def do_POST(self):
            # Insisting on JSON stops a web page in your browser from driving the robot.
            if self.headers.get("Content-Type") != "application/json":
                return self._send(415, {"error": "send application/json"})
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                method, args = body["method"], body.get("args", {})
                if method not in AGENT_METHODS | {"disturb", "reset", "tidy", "policy_state"}:
                    return self._send(404, {"error": "unknown method"})
                if method not in ("images", "status", "watch", "scene", "places", "marked", "close_ups"):
                    robot._log({"call": method, "args": args})
                if method in PROGRAMS and not robot.policy_tried and not robot.free_programs:
                    return self._send(200, {"error": "the policy has not tried yet; start it with wam_act first"})
                self._send(200, getattr(robot, method)(**args))
            except Exception as e:
                self._send(500, {"error": repr(e)})

        def log_message(self, *args):
            pass

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", choices=["mock", "libero", "plane"], default="mock")
    ap.add_argument("--port", type=int, default=8900)
    ap.add_argument("--hz", type=float, default=None, help="lower it to give a slow agent more time")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--slips", type=int, default=1, help="mock only: how many grasps fail")
    ap.add_argument("--suite", default="libero_goal")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--policy-port", type=int, default=8000)
    ap.add_argument("--cameras", action="store_true", help="libero only: find objects with SAM 3 and depth cameras")
    ap.add_argument("--policy", default="pi05", help="libero: pi05 or groot. plane: groot, scripted or scripted:0.3 (with slips)")
    ap.add_argument("--curobo", action="store_true", help="libero only: plan long moves with cuRobo (robot/curobo_server.py)")
    ap.add_argument("--no-oracle", action="store_true", help="hide ground-truth object positions")
    ap.add_argument("--resets", type=int, default=1, help="libero only: resets before the episode, to replay an eval")
    ap.add_argument("--case", default=None, help="libero only: a recorded failure from robot/cases.json")
    ap.add_argument("--cases", default=None, help="another file of cases for --case")
    ap.add_argument("--task", default=None, help="libero only: word the task differently")
    ap.add_argument("--gpu", type=int, default=0, help="plane only: the card Isaac Sim draws on")
    ap.add_argument("--no-agent-cameras", action="store_true", help="plane only: only the two cameras of the policy")
    ap.add_argument("--free-programs", action="store_true", help="for tests: programs may run before the policy has tried")
    ap.add_argument("--drill-signal", action="store_true", help="plane with --no-oracle: the drill reports a screw it has driven down")
    ap.add_argument("--force-guard", type=float, default=0.0, help="plane: pause a policy whose hand travels 3 cm sideways while it "
                    "presses against something with more than this many newtons, as felt by a contact sensor on the hand (0: off; 2 is a fair value)")
    ap.add_argument("--guard", action="store_true", help="plane: pause a policy that pushes the rack, the stand, the wheel base or a loose part across the table")
    args = ap.parse_args()
    if args.force_guard:
        os.environ["PLANE_FEEL"] = "1"  # the plane world then has a contact sensor on the hand
    if args.case:
        cases = json.loads(pathlib.Path(args.cases or pathlib.Path(__file__).parent / "cases.json").read_text())
        if args.case not in cases:
            ap.error("unknown case; choose from: " + ", ".join(cases))
        case = cases[args.case]
        args.world, args.suite, args.task_id = "libero", case["suite"], case["task_id"]
        args.episode, args.resets = case["episode"], case["resets"]
        args.task = args.task or case.get("task")

    if args.world == "plane":
        from plane_world import PlaneWorld as World

        def make():
            return World(seed=args.seed, port=args.policy_port, gpu=args.gpu, agent_cameras=not args.no_agent_cameras,
                         policy="groot" if args.policy == "pi05" else args.policy)
    elif args.world == "mock":
        from mock_world import MockWorld as World

        def make():
            return World(seed=args.seed, slips=args.slips)
    else:
        if args.cameras:
            from camera_world import CameraWorld as World
        else:
            from libero_world import LiberoWorld as World

        def make():
            return World(args.suite, args.task_id, args.episode, args.resets, sentence=args.task, port=args.policy_port,
                         policy=args.policy)

    run_dir = pathlib.Path("runs") / (time.strftime("%Y%m%d-%H%M%S") + "-%d" % args.port)
    run_dir.mkdir(parents=True, exist_ok=True)
    main_thread = args.world == "plane"
    robot = Robot(make, args.hz or World.hz, run_dir, oracle=not args.no_oracle, curobo=args.curobo, own_thread=not main_thread)
    robot.free_programs = args.free_programs
    robot.drill_signal = args.drill_signal
    robot.guard = args.guard
    robot.force_guard = args.force_guard
    if main_thread:
        def announce():
            robot.ready.wait()
            print("robot server on http://127.0.0.1:%d  log: %s" % (args.port, run_dir), flush=True)
            serve(robot, args.port)

        threading.Thread(target=announce, daemon=True).start()
        return robot.run_here()
    robot.ready.wait()
    if robot.error:
        raise SystemExit("could not start the world: " + robot.error)
    print("robot server on http://127.0.0.1:%d  log: %s" % (args.port, run_dir), flush=True)
    serve(robot, args.port)


if __name__ == "__main__":
    main()
