"""The agent's tools for the toy airplane, over MCP (stdio). Talks to robot/robot_server.py --world plane.

The same three kinds of tool as in NVIDIA's picture: the learned policy (wam_act, watch, stop_wam), looking
(get_image, check_assembly) and programs (cap_...). Needs Python 3.10+.
"""
import base64
import json
import os
import urllib.error
import urllib.request

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

ROBOT = os.environ.get("ROBOT_URL", "http://127.0.0.1:8900")
# PLANE_SENSES=pictures: for a server started with --no-oracle. The agent then gets no description of the scene:
# pictures, the gripper, the alerts, and the parts' rough places as a camera above would give them.
# PLANE_SENSES=measured: the same, and check_assembly measures the table with the depth camera above it
# (robot/plane_sight.py): each part's place and state and which steps hold, from colour and depth.
SENSES = os.environ.get("PLANE_SENSES", "truth")
MEASURED = SENSES == "measured"
PICTURES = SENSES in ("pictures", "measured")  # no description of the scene from the simulator
mcp = MCPServer("robot")


def said(pictures_only: str, measured: str = None):
    """The description of a tool in a run without the simulator's description; otherwise its docstring stands."""
    return (measured if MEASURED and measured else pictures_only) if PICTURES else None


def call(method: str, **args) -> dict:
    request = urllib.request.Request(
        ROBOT, json.dumps({"method": method, "args": args}).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=170) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        raise ToolError(e.read().decode()) from e  # only a ToolError's text reaches the agent
    except urllib.error.URLError as e:
        raise ToolError(f"robot server not reachable at {ROBOT}: {e.reason}") from e


def pictures(cameras=("agentview", "wrist")) -> list:
    out = []
    for name, data in call("images").items():
        if name in cameras:
            out += [f"camera: {name}", Image(data=base64.b64decode(data), format="png")]
    return out


def with_pictures(report: dict, cameras=("agentview", "wrist")) -> list:
    return [json.dumps(report)] + pictures(cameras)


def assembly() -> dict:
    """The short form of check_assembly: where each part is, and which steps hold."""
    if PICTURES:
        return "not given in this run: judge from the pictures"
    scene = call("scene")
    if "objects" not in scene:
        return scene
    return dict(where={name: thing["where"] for name, thing in scene["objects"].items()}, steps=scene["assembled"])


@mcp.tool()
def get_task() -> dict:
    """The task, and the instructions the policy understands, in the order of the assembly."""
    return call("task")


@mcp.tool()
def get_image() -> list:
    """Current camera images: from the front, from the wrist and from above."""
    return pictures(("agentview", "wrist", "birdview"))


@mcp.tool(description=said("""Look at the whole table: camera images from the front, from the wrist and from above, with the
    names of the parts and their rough places on the table (x, y to the centimetre, as seen from above). It does not
    say what is in what, how high anything stands or which steps hold: that you judge from the pictures.""",
                           """Measure the table with the depth camera above it. The arm goes to its starting posture, swings aside out
    of that camera's view and comes back (about 10 seconds; the hand ends at its starting posture). Returns each
    part's place and state and which steps hold, measured from colour and depth (heights to the millimetre), and
    pictures from the front and from above. What the gripper holds goes along with the arm and is not measured:
    it is reported as not seen. A measurement, not the truth: a part that is hidden is missed."""))
def check_assembly() -> list:
    """Where every part is, with positions, and how far the assembly has come, with camera images from the front
    and from above. watch and stop_wam already tell the same in short; use this when you need to look closely."""
    if MEASURED:
        return with_pictures(call("sight"), ("agentview", "birdview"))
    if PICTURES:
        return with_pictures(call("places"), ("agentview", "wrist", "birdview"))
    return with_pictures(call("scene"), ("agentview", "birdview"))


@mcp.tool(description=said("""Start the learned policy on the sentence of one step, word for word as in your guide: it knows no
    other sentences. Returns at once; the robot keeps moving. Follow with watch. Calling it again replaces the sentence.
    The policy is paused for you when the gripper has let go of something it held (LET GO), or when the drill reports
    a screw it has driven down (SCREW DRIVEN, if this robot's drill reports); neither says that the step went right.
    In every other case you have to stop it."""))
def wam_act(prompt: str, max_seconds: float = 60) -> dict:
    """Start the learned policy on the sentence of one step, word for word as in your guide: it knows no other
    sentences. Returns at once; the robot keeps moving. Follow with watch. Calling it again replaces the sentence.
    The policy is stopped for you when the goal of the step holds; in every other case you have to stop it."""
    return call("wam_act", prompt=prompt, max_seconds=max_seconds)


@mcp.tool(description=said("""Let the robot run for up to this long (20 at most), returning early on an event (DROPPED, MISSED,
    stalled, LET GO, SCREW DRIVEN, motion ended). Gives new events, the hand's position, the gripper's width and fresh
    camera images from the front and the wrist. Unless it was paused by LET GO or SCREW DRIVEN, the policy keeps moving
    after watch returns, also while you think, until you call stop_wam."""))
def watch(seconds: float = 8) -> list:
    """Let the robot run for up to this long (20 at most), returning early on an event (DROPPED, MISSED, stalled,
    PUSHED, the goal of the step holds, motion ended). Gives new events, robot state, the assembly and fresh camera images.
    Unless the goal of its step holds, the policy keeps moving after watch returns, also while you think, until
    you call stop_wam."""
    return with_pictures(dict(call("watch", seconds=seconds), assembly=assembly()))


@mcp.tool(description=said("Stop the policy now. The robot then stays still for as long as you need. Returns images."))
def stop_wam() -> list:
    """Stop the policy now. The robot then stays still for as long as you need. Returns the assembly and images."""
    return with_pictures(dict(call("stop_wam"), assembly=assembly()))


@mcp.tool()
def move_home() -> list:
    """Bring the arm back to its starting posture. Whatever it holds stays held."""
    return with_pictures(call("home"))


def look_at(place: str) -> list:
    """Look closely at one place, with an EMPTY gripper (it opens the gripper: never while it holds the drill or a
    part you want to keep). The arm first goes out of the way for a picture from the front and one from above, then
    brings the wrist camera straight above the place for a close-up. place: wheel_base, body, top_wing, drill,
    tail_hole, wing_hole or a screw by its name. Returns the three pictures in that order. The hand stays above the
    place, which is also a fair spot to start the next step from."""
    width = call("status")["gripper_width"]
    if 0.004 < width < 0.075:
        raise ToolError("the gripper holds something (width %.3f): put it down or back first, or use check_assembly" % width)
    call("home")
    out = pictures(("agentview", "birdview"))
    report = call("plane_program", name="approach", thing=place)
    close = pictures(("wrist",))
    return [json.dumps(report)] + out + ["camera: wrist, straight above " + place] + close[1:]


if PICTURES and not MEASURED:  # the pictures-only agent's way to verify a step
    mcp.tool()(look_at)


@mcp.tool()
def approach_object(name: str) -> list:
    """Open the gripper and stop a hand's width above a part (wheel_base, body, top_wing, screw_1 to screw_4, drill)
    or a hole (tail_hole, wing_hole). A good place to hand back to the policy from."""
    return with_pictures(call("plane_program", name="approach", thing=name))


@mcp.tool()
def cap_put_down() -> list:
    """Put whatever the gripper holds down on a free spot of the table, open the gripper and lift it."""
    return with_pictures(call("plane_program", name="put_down"))


@mcp.tool(description=said("""Bring a screw back to the screw rack or the drill back to its stand, from wherever it stands upright
    or hangs in the gripper. Not for one that lies on its side (cap_clear for a screw, cap_stand_drill for the drill).
    name: screw_1 to screw_4 or drill, or "held" for whatever the gripper holds."""))
def cap_put_back(name: str) -> list:
    """Bring a screw back to the screw rack or the drill back to its stand, from wherever it stands upright or
    hangs in the gripper. Not for one that lies on its side (cap_clear for a screw, cap_stand_drill for the drill).
    name: screw_1 to screw_4, or drill."""
    return with_pictures(call("plane_program", name="put_back", thing=name))


@mcp.tool()
def cap_clear(name: str) -> list:
    """Take a screw or the drill that lies on its side and lay it on a free spot of the table, out of the way.
    It stays lying. A screw cannot be stood up again; for the drill, cap_stand_drill comes next.
    name: screw_1 to screw_4, or drill."""
    return with_pictures(call("plane_program", name="clear", thing=name))


@mcp.tool()
def cap_stand_drill() -> list:
    """Stand the drill back in its stand when it lies on its side. The hand takes it near its top, lifts it, tips
    over until the drill hangs with its bit down, and lowers it into the stand from the side. Needs free table
    around the drill: if it reports that the drill did not end upright, cap_clear the drill and try once more."""
    return with_pictures(call("plane_program", name="stand_drill"))


@mcp.tool()
def cap_take_off_wing() -> list:
    """Lift the top wing off the body and lay it on the table, the right way round for the policy to take it."""
    return with_pictures(call("plane_program", name="take_off_wing"))


@mcp.tool()
def cap_do_step(step: str) -> list:
    """Do one step of the assembly by program instead of by the policy. Only after the policy has failed at this
    step twice. step: body, tail_screw, tail_tight, tail_drill, wing, wing_screw, wing_tight or wing_drill."""
    return with_pictures(call("plane_program", name=step))


@mcp.tool(description=said("""The final check: take the top wing by its knob and pull it up two centimetres. Tells how many grams
    the hand lifted. The top wing weighs 80 g, the body 200 g, the wheel base 250 g, a screw 20 g."""))
def cap_tug_wing() -> list:
    """The final check: take the top wing and pull it up two centimetres. Tells whether the airplane came along."""
    return with_pictures(call("plane_program", name="tug_wing"))


@mcp.tool()
def move_to_pose(x: float, y: float, z: float) -> list:
    """Move the gripper in a straight line to a position, keeping its orientation. Stops the policy."""
    return with_pictures(call("move_to_pose", x=x, y=y, z=z))


@mcp.tool()
def set_gripper(closed: bool) -> list:
    """Close or open the gripper. Stops the policy."""
    return with_pictures(call("set_gripper", closed=closed))


if __name__ == "__main__":
    mcp.run()
