"""Calls every tool once through a real MCP client, on whatever robot server is running, and shows what comes back.

    ROBOT_URL=http://127.0.0.1:8900 .venv/bin/python test_tools.py "moka pot,stove burner" "moka pot" "stove burner" [DRAWER]

Arguments: what to look for, the thing to move, where to put it, and optionally a drawer to open and close.
A tool that breaks is marked BROKEN; "error" with a reason is an answer, not a break. Not an LLM run.
"""
import asyncio
import os
import pathlib
import sys
import time

from mcp import ClientSession, StdioServerParameters, stdio_client

LOOK, THING, TARGET = sys.argv[1].split(","), sys.argv[2], sys.argv[3]
DRAWER = sys.argv[4] if len(sys.argv) > 4 else None
PROGRAM = "x, y, z = position(thing)\nmove_to(x, y, z + 0.2)\nsay('above it')\n"


async def main():
    env = {k: os.environ[k] for k in ("ROBOT_URL", "PATH") if k in os.environ}
    server = StdioServerParameters(command=sys.executable, args=[str(pathlib.Path(__file__).parent / "mcp_server.py")], env=env)
    broken, used = [], set()
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        names = {t.name for t in (await session.list_tools()).tools}

        async def tool(tool_name, /, **args):
            start = time.time()
            result = await session.call_tool(tool_name, args)
            text = " ".join(getattr(c, "text", "[picture]") for c in result.content)
            bad = result.is_error or "Error(" in text or "Traceback" in text
            used.add(tool_name)
            broken.extend([tool_name] * bad)
            print("%-7s %4.1f s  %s %s\n        %s" % ("BROKEN" if bad else "ok", time.time() - start, tool_name, args or "", " ".join(text.split())[:260]), flush=True)
            return text

        await tool("get_task")
        await tool("get_image")
        await tool("get_robot_state")
        await tool("look_for", things=LOOK)
        await tool("check_scene")
        for name in (THING, THING + " 1", TARGET, "no such thing"):
            await tool("localize_object", name=name)
        await tool("wam_act", prompt="do nothing special")
        await tool("watch", seconds=1)
        await tool("stop_wam")
        await tool("move_home")
        await tool("view_from_above")
        await tool("mark_place", name="spare spot", x=500, y=500)
        await tool("approach_object", name=THING + " 1")
        await tool("saved_programs")
        await tool("run_program", code=PROGRAM, thing=THING + " 1")
        await tool("run_saved_program", name="no such program")
        await tool("move_to_pose", x=-0.1, y=0.0, z=1.2)
        await tool("set_gripper", closed=True)
        await tool("set_gripper", closed=False)
        await tool("move_home")
        if DRAWER:
            await tool("cap_open_drawer", name=DRAWER)
            await tool("cap_close_drawer", name=DRAWER)
        await tool("cap_set_aside", name=THING + " 1")
        await tool("cap_pick_and_place", name=THING + " 1", target=TARGET)
        await tool("check_scene")
    print("\nnot called:", sorted(names - used))
    print("broken:", broken or "none")


asyncio.run(main())
