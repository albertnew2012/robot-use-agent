# The full pipeline in the debugger

The whole run of `runs/H1-g-t0-e17.mp4`, with every Python process of it under VS Code's debugger: the agent
(Qwen 3.8 through Claude Code) is given the task "put both the alphabet soup and the tomato sauce in the basket",
starts the policy (GR00T N1.7), watches it fail, and repairs with its tools and programs.

## What runs

    03c  agent           Claude Code runs the loop, Qwen 3.8 decides each step
           |
           |-- every model call --> 03b  proxy, port 11500 --> Ollama, port 11434 (Qwen 3.8)
           |
           |-- every tool call ---> 03d  MCP server (mcp_server.py, the 23 tools)
                                           |
                                           v  HTTP
                                    03a  robot server, port 8900 (robot/robot_server.py)
                                           |-- LIBERO simulator, in the same process
                                           |-- policy server, port 8005 (GR00T N1.7)    helper
                                           |-- SAM 3 server, port 8020                  helper
                                           |-- cuRobo server, port 8030                 helper

    live view, port 8910 (live_view.py)    reads the pictures 03a saves             helper

| Debug configuration | Process | Stops where |
|---|---|---|
| `03a - full pipeline - robot server (simulator, policy client, programs)` | [03a_robot_server.py](03a_robot_server.py): starts the helpers, then `robot/robot_server.py` | line 1, then your breakpoints |
| `03b - full pipeline - agent proxy (what the model is sent)` | [03b_agent_proxy.py](03b_agent_proxy.py): `agent_proxy.py` | line 1, then your breakpoints |
| `03c - full pipeline - agent (Claude Code with Qwen, every step)` | [03c_agent.py](03c_agent.py): starts `./run_agent_qwen.sh` and reads the agent's messages | line 1, then your breakpoints |
| `03d - full pipeline - MCP server (waits for Claude Code to start it)` | [03d_mcp_server.py](03d_mcp_server.py): `mcp_server.py`, started by Claude Code | once when Claude Code starts it, then your breakpoints |

Claude Code and Ollama are not Python and cannot be stepped through. What goes into the model and what comes out
is visible in 03b; what Claude Code makes of it, step by step, in 03c. The helpers are not debugged.

## Use it

1. Run and Debug: `03 - full pipeline - all four together`. Four sessions start. The Call Stack panel lists them;
   click a session there to make F5, F10 and F11 act on it.
2. 03a, 03b and 03c each stop on their line 1: press F5 in each.
3. 03a starts the helpers (47 seconds the first time, 1 second when they already run), builds the scene and
   prints `robot server on http://127.0.0.1:8900`, then the address of the live view as its last line. 03c
   waits for the robot server, then starts the agent.
4. Claude Code starts the MCP server. The 03d session stops once, in [03d_mcp_server.py](03d_mcp_server.py):
   press F5. Claude Code waits for it.
5. The run goes. 03c's terminal shows every step: `thinks`, `SAYS`, `CALL`, `got`. At the end it prints the
   simulator's verdict and makes `runs/debug-agent-<time>.mp4`.

One at a time also works: 03a first; 03b and 03d only if you want to stop in them; 03c last.
Shift+F5 on the compound stops all four. The helpers stay up: `./study/full_pipeline/helpers.sh stop` ends them.

Without a debugger, `./study/full_pipeline/run.sh` runs the same thing through, with the usual 10 minutes for the
agent.

## Live view

The simulator has no window: LIBERO renders its cameras off screen. To watch a run while it goes, open
`http://127.0.0.1:8910`. In VS Code: Ctrl+Shift+P, `Simple Browser: Show`, and give it that address; the view
then sits in an editor tab next to the debugger. It is laid out like the videos (`runs/H1-g-t0-e17.mp4`):

| Where | What |
|---|---|
| left | the table camera, about ten pictures a second while the arm moves |
| above it | the run's folder, and how the time so far divides into policy, programs and thinking |
| below it | `ROBOT MOVING`, `THINKING`, `WAITING FOR THE AGENT` or `RUN ENDED`, and the simulated time |
| right, top | the agent's last words |
| right, middle | its last four tool calls: the policy green, `stop_wam` red, programs and moves amber, looking blue |
| under the calls | an alert the robot server raised (`MISSED`, `DROPPED`, ...), until the agent acts on it |
| right, bottom | the wrist camera while the arm moves; otherwise the picture the agent was last shown |

- [live_view.py](live_view.py) only reads files in `runs/`: the pictures and `events.jsonl` the robot server
  writes into its run folder, and the agent's lines (`debug-agent-<time>.jsonl`, written by 03c). It never asks
  the simulator for anything, so it cannot disturb a run or hang at a breakpoint.
- Pictures are saved only while the arm moves. The view stands still when the arm does, and after 03a has
  started it says "no picture yet" until the agent's first motion.
- At a breakpoint in 03a the view stays on the last picture and says `THINKING`; it cannot tell a pause from a
  thought. It goes on when you continue.
- It shows the run folder in `runs/` that was written to last: a robot server that has just started, or the one
  that moved last, on whichever port. After a run has ended, its last state stays.
- An alert appears the moment the robot server notes it, which is before the agent has been told.
- 03c started again is a new agent on the same robot server. The words, the calls and the three shares start
  anew with it. The simulated time and the scene do not: 03c does not reset the simulator, so the new agent
  finds the table as the last one left it. A fresh scene needs 03a started again.
- The pictures are 256 x 256, as the policy sees them.

## Where to put breakpoints

| What you want to see | Where | Session |
|---|---|---|
| Every step of the agent's loop, the whole message in `event` | `show`, [03c_agent.py:127](03c_agent.py#L127) | 03c |
| What the model is sent: `body["messages"]`, `body["tools"]` | `do_POST`, [agent_proxy.py:194](../../agent_proxy.py#L194) | 03b |
| What the proxy changed in the request | `tidy`, [agent_proxy.py:97](../../agent_proxy.py#L97) | 03b |
| The model's answer coming back | `relay`, [agent_proxy.py:155](../../agent_proxy.py#L155) | 03b |
| Only what a tool answered, e.g. the task after `get_task`: `parts` | `show`, [03c_agent.py:141](03c_agent.py#L141) | 03c |
| A tool call leaving the agent: `method`, `args` | `call`, [mcp_server.py:17](../../mcp_server.py#L17) | 03d |
| One tool as the agent sees it, e.g. `cap_pick_and_place` | [mcp_server.py:158](../../mcp_server.py#L158) | 03d |
| A tool call arriving at the robot | `do_POST`, [robot_server.py:742](../../robot/robot_server.py#L742) | 03a |
| The policy being started | `wam_act`, [robot_server.py:351](../../robot/robot_server.py#L351) | 03a |
| One question to the policy: pictures and state out, actions back | `action`, [libero_world.py:435](../../robot/libero_world.py#L435), and `infer`, line 418 | 03a |
| A look: pictures, SAM 3, depth points | `_look`, [camera_world.py:122](../../robot/camera_world.py#L122), and `find`, [perception.py:145](../../robot/perception.py#L145) | 03a |
| What the agent is told about the scene | `recall`, [camera_world.py:489](../../robot/camera_world.py#L489) | 03a |
| A program, e.g. pick and place | `pick_and_place`, [cap_programs.py:242](../../robot/cap_programs.py#L242) | 03a |
| A planned move (cuRobo) | `travel`, [robot_server.py:543](../../robot/robot_server.py#L543) | 03a |

## Things to know

- **What a pause freezes.** A breakpoint in 03a freezes the simulator and the robot; the agent simply waits for
  its tool call. A breakpoint in 03d or 03b holds one tool call or one model call. A breakpoint in 03c stops only
  the printing: the agent goes on until its output pipe is full.
- **The model does not think before a step.** After every tool call the arm stands still until the model has
  decided the next one. With its usual thinking that took 10 to 40 seconds a step; 03b and 03c switch it off
  (`THINK_CHARS=0`, read by `agent_proxy.py`), which leaves a few seconds. It may decide worse for it:
  `THINK_CHARS=9000` in front of the command brings the thinking back. 03c stops a proxy left by an earlier
  run, so that the setting takes effect.
- **Limits are raised under the debugger.** The agent gets 4 hours instead of 10 minutes, and a tool call, a
  model call and the start of the MCP server may take as long. Motions are limited by simulated steps, not by the
  clock. Without the debugger nothing is changed.
- **The agent decides, and Qwen does not decide the same way twice.** Which tools are called, and whether
  `cap_pick_and_place` is among them, differs from run to run. A program is only allowed after the policy has
  tried. For a fixed call of that program use 02a ([study/pick_and_place](../pick_and_place/README.md)).
- **Expressions while paused in 03a.** The simulator runs on its own thread, and most `robot.…` calls
  (`robot.scene()`, `robot.look(...)`) wait for that thread, which a pause freezes too. The setting
  `PYDEVD_UNBLOCK_THREADS_TIMEOUT=2` in the configuration lets the other threads run when an expression has
  waited 2 seconds, so such an expression answers after 2 seconds instead of hanging. While it is answered the
  simulator runs: a motion that was under way moves on a little.
- **A breakpoint on `call` in mcp_server.py stops twice per call.** The statement is written over three lines, and
  Python 3.12 comes back to its first line. Press F5 twice.
- **03d and `stopOnEntry`.** VS Code applies that setting only to programs it launches itself. The MCP server is
  launched by Claude Code, so [03d_mcp_server.py](03d_mcp_server.py) makes the one stop on entry itself. If the
  03d session is not running, the MCP server starts without a debugger.
- **GPU memory.** With everything up, GPU 1 carries about 23 of 24.5 GB (GR00T 6.5, SAM 3 5.7, cuRobo 1.0,
  rendering about 1.7, and 8 of Qwen's 23.6). There is no room for a second simulator: do not run 02a next to it.
- **Ports.** 8900 robot server, 11500 proxy, 5679 debugger of the MCP server, 8005, 8020 and 8030 helpers,
  11434 Ollama. 03a refuses to start if 8900 is taken. 03b replaces a proxy left over from an earlier run.
- **Two files outside this folder were given a switch for this,** both without effect unless set:
  `MCP_CONFIG` in `run_agent_qwen.sh` (which file names the MCP server) and `ROBOT_TIMEOUT` in `mcp_server.py`
  (seconds one tool call may take, 150 by default).
- **What a run leaves:** the robot server's pictures and events in `runs/<time>-8900/`, the agent's messages in
  `runs/debug-agent-<time>.jsonl`, the video beside it, the helpers' logs in `tmp/helper_*.log`.

## How this was checked

- One run without a debugger through `run.sh` (28 December, `runs/debug-agent-20261228-135252.mp4`): helpers up
  after 47 seconds, 17 tool calls in the agent's 10 minutes, among them `wam_act`, `stop_wam`, `check_scene`,
  the recover skill, `cap_set_aside`, `run_program` and `cap_pick_and_place` twice. The agent was cut off by the
  time limit; the simulator counted the task as solved at that moment. Verdict and video were made.
- The debugger parts were checked by a script playing VS Code: 03d stops once on entry, answers Claude Code after
  Continue, lists 23 tools, and a breakpoint in `call` is hit by a tool call. An expression that needs the
  simulator thread hangs without `PYDEVD_UNBLOCK_THREADS_TIMEOUT` and answers after 2.0 seconds with it.
- The real Claude Code waits for the MCP server on its entry stop: held there for 40 seconds, it printed nothing,
  and 0.6 seconds after Continue it reported the server connected with 23 tools.
- Not checked: the four sessions together inside VS Code itself.
