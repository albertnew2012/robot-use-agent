"""03d - The MCP server of the full pipeline, with VS Code's debugger let in.

Claude Code starts the MCP server itself, as a child process, and talks to it over its standard input and output.
VS Code therefore cannot launch it. Instead:

  - the VS Code configuration "03d - full pipeline - MCP server" only waits on port 5679;
  - 03c tells Claude Code to start this file in place of mcp_server.py (study/full_pipeline/mcp.debug.json);
  - this file connects to the waiting debugger, stops once (press F5), and then runs mcp_server.py unchanged.

    Claude Code (03c) -> THIS: mcp_server.py, the agent's 23 tools -> robot server (03a), port 8900

If no debugger waits on the port, mcp_server.py runs without one.
Nothing may be printed to standard output here: that is the line to Claude Code.
"""
import os
import pathlib
import runpy
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
port, libs = os.environ.get("MCP_DEBUG_PORT"), os.environ.get("DEBUGPY_LIBS")

if port and libs:
    sys.path.insert(0, libs)  # the debugger library of VS Code's own extension: this venv has none
    try:
        import debugpy

        debugpy.connect(("127.0.0.1", int(port)))
        debugpy.wait_for_client()
        debugpy.breakpoint()  # the debugger stops on the next line
    except Exception as e:
        print("03d: no debugger on port %s (%s); running without" % (port, e), file=sys.stderr, flush=True)

runpy.run_path(str(ROOT / "mcp_server.py"), run_name="__main__")
