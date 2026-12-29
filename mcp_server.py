"""The agent's tools, over MCP (stdio). Talks to robot/robot_server.py. Needs Python 3.10+."""
import base64
import json
import os
import urllib.error
import urllib.request

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

ROBOT = os.environ.get("ROBOT_URL", "http://127.0.0.1:8900")
WAIT = float(os.environ.get("ROBOT_TIMEOUT", 150))  # seconds for one call; longer when you sit on a breakpoint
mcp = MCPServer("robot")


def call(method: str, **args) -> dict:
    request = urllib.request.Request(
        ROBOT, json.dumps({"method": method, "args": args}).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=WAIT) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        raise ToolError(e.read().decode()) from e  # only a ToolError's text reaches the agent
    except urllib.error.URLError as e:
        raise ToolError(f"robot server not reachable at {ROBOT}: {e.reason}") from e


def pictures() -> list:
    out = []
    for name, data in call("images").items():
        out += [f"camera: {name}", Image(data=base64.b64decode(data), format="png")]
    return out


@mcp.tool()
def get_task() -> dict:
    """The task to carry out, and where object positions come from."""
    return call("task")


@mcp.tool()
def get_image() -> list:
    """Current camera images."""
    return pictures()


@mcp.tool()
def get_robot_state() -> dict:
    """End-effector position, gripper width, and the current or last motion."""
    return call("status")


def scene_with_marks(report: dict) -> list:
    out = [json.dumps(report)]
    for title, data in call("marked").items():
        out += ["camera: %s, with the names of what was found" % title, Image(data=base64.b64decode(data), format="png")]
    return out


@mcp.tool()
def look_for(things: list[str]) -> list:
    """Find things with the cameras, by short plain descriptions of what they look like: "stove burner", "drawer handle",
    "organizer". Common things (bottle, can, box, bowl, plate, mug, basket, coffee pot, book) are always searched.
    Similar things get numbers, such as bottle_1 and bottle_2. Returns their measured positions and
    the picture with names drawn on, and close-ups with their names above: read the labels there to tell which is which,
    a name like can_1 only describes the shape. Names stay the same in later looks."""
    out = scene_with_marks(call("look", things=things))
    for data in call("close_ups").values():
        out += ["close-ups, one column per thing", Image(data=base64.b64decode(data), format="png")]
    return out


@mcp.tool()
def view_from_above() -> list:
    """Swing the arm out of the way, take a picture from above, and bring the arm home. Stops the policy. Use it before
    mark_place when the place you need is hidden behind the arm."""
    report = call("clear_view")
    pictures_ = report.pop("pictures", {})
    out = [json.dumps(report)]
    if "from above" in pictures_:
        out += ["camera: from above", Image(data=base64.b64decode(pictures_["from above"]), format="png")]
    return out


@mcp.tool()
def mark_place(name: str, x: float, y: float) -> dict:
    """Give a name to a flat place in the picture from above, so that programs can put things there: a compartment, a
    burner, a free spot. Point at the middle of its floor: x and y run from 0 (left, top) to 1000 (right, bottom)."""
    return call("mark_place", name=name, x=x, y=y)


@mcp.tool()
def check_scene() -> list:
    """Measured list of every object: its position, how far it leans, and what it stands on or in, plus how far
    each drawer is open and the names of the places, such as basket_1_contain_region or drawer_top_inside.
    Use it to check a result: small errors do not show in images."""
    return scene_with_marks(call("scene"))


@mcp.tool()
def localize_object(name: str) -> dict:
    """3D position of one named object or place. An unknown name returns the list of known names."""
    return call("locate", name=name)


@mcp.tool()
def wam_act(prompt: str, max_seconds: float = 30) -> dict:
    """Start the learned policy on one short instruction. Returns at once; the robot keeps moving.
    Follow with watch. Calling it again replaces the instruction."""
    return call("wam_act", prompt=prompt, max_seconds=max_seconds)


@mcp.tool()
def watch(seconds: float = 4) -> list:
    """Let the robot run for up to this long, returning early on an event (DROPPED, MISSED, stalled,
    motion ended). Gives new events, robot state and fresh camera images.
    The policy keeps moving after watch returns, also while you think, until you call stop_wam."""
    report = call("watch", seconds=seconds)
    return [json.dumps(report)] + pictures()


@mcp.tool()
def stop_wam() -> list:
    """Stop the policy now. The robot then stays still for as long as you need. Costs nothing: the policy has no
    memory, so wam_act with the same sentence carries on from here. Returns camera images."""
    hint = "Next: check_scene, then the recover skill. If nothing has moved or fallen yet, that is move_home and wam_act " \
           "with the task sentence once more; programs come after that."
    return [json.dumps(dict(call("stop_wam"), hint=hint))] + pictures()


def program(method: str, **args) -> list:
    return [json.dumps(call(method, **args))] + pictures()


@mcp.tool()
def move_home() -> list:
    """Bring the arm back to its starting posture, joint by joint. Use it when a motion ends as "blocked" or the
    policy is stuck or wanders: a stretched or twisted arm cannot recover by itself. Keeps holding what it holds."""
    return program("home")


@mcp.tool()
def approach_object(name: str) -> list:
    """Open the gripper and stop right above a named object, ready for wam_act to continue from there."""
    return program("approach", name=name)


@mcp.tool()
def cap_set_aside(name: str) -> list:
    """Program: pick up an object, also a leaning or fallen one or one that is still held, and set it upright on
    the table: back where it stood at the start if that spot is free, else on the nearest clear spot. Repairs a scene
    or clears something out of the way, so that the policy can continue. If something is in or on the object, move that first. Ends with the arm at home."""
    return program("stand_up", name=name)


@mcp.tool()
def cap_pick_and_place(name: str, target: str) -> list:
    """Program: grasp an object and put it upright on or in a target, which is another object or a place from
    check_scene such as a compartment or a burner. Does the whole job without the policy."""
    return program("pick_and_place", name=name, target=target)


@mcp.tool()
def cap_open_drawer(name: str) -> list:
    """Program: pull a drawer open by its handle. Name it as in check_scene. Close other open drawers first."""
    return program("open_drawer", name=name)


@mcp.tool()
def cap_close_drawer(name: str) -> list:
    """Program: push a drawer shut."""
    return program("close_drawer", name=name)


@mcp.tool()
def run_program(code: str, thing: str = "", target: str = "", save_as: str = "", purpose: str = "") -> list:
    """Write your own program when no ready one fits, for example to push, nudge, pull or turn something. A small part
    of Python: numbers, lists, if, for, while, and these commands (metres; +x away from the robot, +y its left, +z up):
    position(name) -> [x, y, z]; size(name); lean(name) in degrees; is_on(name, place); hand() -> [x, y, z];
    width() of the gripper; holding(); move_to(x, y, z) -> reached?; move_by(dx, dy, dz) -> reached?;
    point_hand("down" | "forward" | "back" | "left" | "right"); turn_hand(degrees); open_gripper(); close_gripper();
    grasp(name) picks up by shape; put(name, x, y, z) sets a grasped thing down with its foot at that spot;
    look(); home(); say(...) for your notes; fail(reason). Also `table` (height of the table), `high` (safe height),
    and `thing` and `target`, the names given here. No imports, no functions, no attributes.
    With save_as and a purpose, a program that finishes is kept for later runs."""
    return program("run_program", code=code, thing=thing, target=target, save_as=save_as, purpose=purpose)


@mcp.tool()
def saved_programs() -> dict:
    """Programs that earlier runs wrote and kept: name and purpose. Start one with run_saved_program."""
    return call("saved_programs")


@mcp.tool()
def run_saved_program(name: str, thing: str = "", target: str = "") -> list:
    """Start a kept program, with the names of the thing and the target it should work on."""
    return program("run_saved", name=name, thing=thing, target=target)


@mcp.tool()
def move_to_pose(x: float, y: float, z: float) -> list:
    """Move the gripper in a straight line to a position, keeping its orientation. Stops the policy.
    No obstacle avoidance: lift before travelling sideways. Returns camera images."""
    return [json.dumps(call("move_to_pose", x=x, y=y, z=z))] + pictures()


@mcp.tool()
def move_to_joints(joints: list[float]) -> list:
    """Move the arm to seven joint angles in radians, around obstacles if a planner is running. Stops the policy."""
    return program("move_to_joints", joints=joints)


@mcp.tool()
def set_gripper(closed: bool) -> list:
    """Close or open the gripper. Stops the policy. Returns camera images."""
    return [json.dumps(call("set_gripper", closed=closed))] + pictures()


if __name__ == "__main__":
    mcp.run()
