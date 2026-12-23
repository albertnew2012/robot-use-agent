"""The agent's tools, over MCP (stdio). Talks to robot/robot_server.py. Needs Python 3.10+."""
import base64
import json
import os
import urllib.error
import urllib.request

from mcp.server.mcpserver import Image, MCPServer

ROBOT = os.environ.get("ROBOT_URL", "http://127.0.0.1:8900")
mcp = MCPServer("robot")


def call(method: str, **args) -> dict:
    request = urllib.request.Request(
        ROBOT, json.dumps({"method": method, "args": args}).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=150) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read().decode()) from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"robot server not reachable at {ROBOT}: {e.reason}") from e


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


@mcp.tool()
def check_scene() -> dict:
    """Measured list of every object: its position, how far it leans, and what it stands on or in, plus how far
    each drawer is open and the names of the places. Use it to check a result: small errors do not show in images."""
    return call("scene")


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
    return [json.dumps(call("stop_wam"))] + pictures()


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
def move_to_pose(x: float, y: float, z: float) -> list:
    """Move the gripper in a straight line to a position, keeping its orientation. Stops the policy.
    No obstacle avoidance: lift before travelling sideways. Returns camera images."""
    return [json.dumps(call("move_to_pose", x=x, y=y, z=z))] + pictures()


@mcp.tool()
def set_gripper(closed: bool) -> list:
    """Close or open the gripper. Stops the policy. Returns camera images."""
    return [json.dumps(call("set_gripper", closed=closed))] + pictures()


if __name__ == "__main__":
    mcp.run()
