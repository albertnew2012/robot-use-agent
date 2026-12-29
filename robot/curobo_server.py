"""Plans collision-free arm motions with NVIDIA cuRobo. A small HTTP server, like the policy and SAM 3 servers.

    .venv/bin/python robot/curobo_server.py                 # port 8030

Everything is in the frame of the robot's base, in metres and radians; quaternions are w, x, y, z.
POST /plan  {"start": 7 joints, "goal": [x, y, z, qw, qx, qy, qz] of the hand link or 7 joints,
             "boxes": [[cx, cy, cz, dx, dy, dz], ...], "held": [[x, y, z, r], ...] balls around a held object}
     gives  {"ok": true, "path": [7 joints, ...], "dt": seconds between them, "ms": planning time}
POST /fk    {"joints": [7 joints, ...]}   gives  {"poses": [[x, y, z, qw, qx, qy, qz], ...]}
"""
import argparse
import json
import pathlib
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import yaml
from curobo._src.state.state_joint_trajectory_ops import trim_joint_state_trajectory
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.scene import Cuboid
from curobo.scene import Scene as SceneCfg
from curobo.types import GoalToolPose, JointState, Pose

MAX_BOXES, HELD_BALLS = 400, 24


class Planner:
    def __init__(self):
        import curobo

        root = pathlib.Path(curobo.__file__).parent / "content" / "configs" / "robot" / "franka.yml"
        robot = yaml.safe_load(root.read_text())
        robot["robot_cfg"]["kinematics"]["extra_collision_spheres"]["attached_object"] = HELD_BALLS
        far = [Cuboid(name="b0", pose=[5.0, 5.0, 5.0, 1, 0, 0, 0], dims=[0.1, 0.1, 0.1])]
        self.planner = MotionPlanner(MotionPlannerCfg.create(
            robot=robot, scene_model=None, collision_cache={"cuboid": MAX_BOXES}, graph_planner_algorithm="rrt",
            position_tolerance=0.003, orientation_tolerance=0.03, interpolation_dt=0.02))
        self.planner.update_world(SceneCfg(cuboid=far))
        self.planner.warmup(enable_graph=True, num_warmup_iterations=3)
        self.lock, self.holding = threading.Lock(), False

    def state(self, joints):
        q = torch.tensor(joints, dtype=torch.float32, device="cuda").reshape(-1, 7)
        return JointState.from_position(q, joint_names=self.planner.joint_names)

    def fk(self, joints):
        poses = self.planner.compute_kinematics(self.state(joints)).tool_poses
        link = poses.get_link_pose("panda_hand")
        return torch.cat([link.position, link.quaternion], -1).reshape(-1, 7).tolist()

    def plan(self, start, goal, boxes=(), held=()):
        p, begin = self.planner, time.time()
        if len(boxes) > MAX_BOXES:
            return dict(ok=False, why="too many obstacles: %d" % len(boxes))
        scene = [Cuboid(name="b%d" % i, pose=[*b[:3], 1, 0, 0, 0], dims=list(b[3:])) for i, b in enumerate(boxes)]
        p.update_world(SceneCfg(cuboid=scene or [Cuboid(name="b0", pose=[5.0, 5.0, 5.0, 1, 0, 0, 0], dims=[0.1, 0.1, 0.1])]))
        now = self.state(start)
        if self.holding:
            p.attachment_manager.detach("attached_object")
            self.holding = False
        if held:
            balls = torch.tensor(list(held)[:HELD_BALLS], dtype=torch.float32, device="cuda")
            p.attachment_manager.update(balls, now)
            self.holding = True
        if len(goal) == 7 and abs(sum(v * v for v in goal[3:]) - 1) < 1e-2 and max(map(abs, goal[:3])) < 1.5 and self.is_pose:
            pose = Pose(position=torch.tensor([goal[:3]], dtype=torch.float32, device="cuda"),
                        quaternion=torch.tensor([goal[3:]], dtype=torch.float32, device="cuda"))
            result = p.plan_pose(GoalToolPose.from_poses({"panda_hand": pose}, num_goalset=1), now, max_attempts=6)
        else:
            result = p.plan_cspace(self.state(goal), now, max_attempts=6)
        took = round(1000 * (time.time() - begin))
        if result is None or not bool(result.success.any()):
            return dict(ok=False, why=str(getattr(result, "status", None) or "no path found"), ms=took)
        path = result.get_interpolated_plan()
        q = path.position
        q = q[:, 0] if q.ndim == 4 else q.unsqueeze(0) if q.ndim == 2 else q
        last = getattr(result, "interpolated_last_tstep", None)
        n = int(last.reshape(-1)[0]) if last is not None else q.shape[-2]
        dt = float(path.dt.reshape(-1)[0]) if path.dt is not None else 0.02
        return dict(ok=True, path=q[0, : n or q.shape[-2], :7].tolist(), dt=dt, ms=took)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8030)
    args = ap.parse_args()
    planner = Planner()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with planner.lock:
                    if self.path == "/fk":
                        result = {"poses": planner.fk(body["joints"])}
                    else:
                        planner.is_pose = body.pop("pose", True)
                        result = planner.plan(**body)
                        print({k: v for k, v in result.items() if k != "path"}, len(result.get("path", [])), flush=True)
                code = 200
            except Exception as e:
                import traceback

                traceback.print_exc()
                result, code = {"ok": False, "why": repr(e)}, 500
            data = json.dumps(result).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    print("curobo server on http://127.0.0.1:%d" % args.port, flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
