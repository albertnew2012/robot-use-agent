"""Plays the agent with a fixed script, through a real MCP client: start, watch, intervene, recover.

Start `python robot/robot_server.py --world mock` first. This is a plumbing test, not an LLM run.
"""
import asyncio
import json
import os
import pathlib
import sys
import urllib.request

from mcp import ClientSession, StdioServerParameters, stdio_client

HERE = pathlib.Path(__file__).parent


async def main():
    params = StdioServerParameters(command=sys.executable, args=[str(HERE / "mcp_server.py")],
                                   env={k: os.environ[k] for k in ("ROBOT_URL", "PATH") if k in os.environ})
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        print("tools:", [t.name for t in (await session.list_tools()).tools])

        async def tool(tool_name, /, **args):
            result = await session.call_tool(tool_name, args)
            assert not result.is_error, result.content
            return json.loads(result.content[0].text)

        async def run(prompt):
            await tool("wam_act", prompt=prompt)
            while True:
                report = await tool("watch", seconds=4)
                for event in report["new_events"]:
                    print("   event:", event["text"])
                    if "closed on nothing" in event["text"]:
                        await tool("stop_wam")
                        return "dropped"
                    if "stalled" in event["text"]:
                        await tool("stop_wam")
                        return "stalled"
                if report["motion"]["state"] != "running":
                    return report["motion"]["reason"]

        print("task:", (await tool("get_task"))["task"])
        for block, side in (("red", "left"), ("blue", "right")):
            prompt = f"put the {block} block in the {side} tray"
            for attempt in (1, 2, 3):
                print(f"attempt {attempt}: {prompt}")
                outcome = await run(prompt)
                print("   outcome:", outcome)
                position = (await tool("localize_object", name=f"{block} block"))["position"]
                tray = (await tool("localize_object", name=f"{side} tray"))["position"]
                if outcome != "dropped" and abs(position[0] - tray[0]) < 0.06 and abs(position[1] - tray[1]) < 0.06:
                    print("   verified")
                    break
                await tool("set_gripper", closed=False)
                here = (await tool("get_robot_state"))["eef_position"]
                await tool("move_to_pose", x=here[0], y=here[1], z=0.18)
    print("ground truth:", urllib.request.urlopen(os.environ.get("ROBOT_URL", "http://127.0.0.1:8900") + "/eval").read().decode())


asyncio.run(main())
