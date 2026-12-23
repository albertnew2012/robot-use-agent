"""pi0.5 without any help on some cases: the baseline. Runs in the simulator venv, several cases one after another.

    see eval/run_alone.sh;  arguments: cases.json out_folder policy_port seconds cameras(0/1) case [case ...]
"""
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "robot"))
import robot_server  # noqa: E402

cases, out, port = json.load(open(sys.argv[1])), pathlib.Path(sys.argv[2]), int(sys.argv[3])
seconds, cameras = float(sys.argv[4]), sys.argv[5] == "1"
if cameras:
    from camera_world import CameraWorld as World
else:
    from libero_world import LiberoWorld as World

for name in sys.argv[6:]:
    c, folder = cases[name], out / name
    folder.mkdir(parents=True, exist_ok=True)
    robot = robot_server.Robot(lambda: World(c["suite"], c["task_id"], c["episode"], c["resets"],
                                             sentence=c.get("task"), port=port, policy=os.environ.get("POLICY", "pi05")), 20, folder, record=False)
    robot.ready.wait()
    if robot.error:
        print(name, "ERROR", robot.error, flush=True)
        continue
    if cameras:
        robot.look(["bottle", "bowl", "box"])  # the agent looks before it starts the policy: do the same here
    robot.wam_act(robot.world.task, min(seconds, 90))
    while robot.job["state"] == "running" and not robot.success_ever:
        time.sleep(0.05)
    robot.stop_wam()
    result = dict(case=name, solved=robot.success_ever, steps=robot.steps, task=robot.world.task,
                  events=[(e["step"], e["text"].split(":")[0]) for e in robot.events], scene=robot.scene() if not cameras else None)
    (folder / "alone.json").write_text(json.dumps(result))
    print(name, "solved" if result["solved"] else "FAILS", robot.steps, result["events"][:4], flush=True)
    robot.close()
