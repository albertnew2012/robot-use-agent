# robot-use-agent

An agent supervises a robot policy: it starts the policy, watches it, stops it when something goes wrong, repairs
the scene with programs, and hands back. This is the supervision layer of NVIDIA's
[GR00T 2](https://research.nvidia.com/labs/gear/gr00t-2/) pipeline, rebuilt small enough to read and to step
through. The agent is Qwen 3.8, running locally through Ollama, with Claude Code as its harness.

![The agent stops GR00T N1.7 after it knocks a can over, and puts the can into the basket with a program](media/demo_g-t0-e17.gif)

One run on LIBERO, case `g-t0-e17`. GR00T N1.7 is given "put both the alphabet soup and the tomato sauce in the
basket", gets one can in and knocks the other over. The agent is alerted, stops the policy, and places the fallen
can with a program; the simulator's verdict is SUCCESS. Left: the table camera. Right: the agent's words, its tool
calls, and the picture it was last shown.

The run took 507 seconds. The full video (2 min 18 s) shows the robot's motion at its own speed and shortens the
agent's thinking: [media/demo_g-t0-e17.mp4](media/demo_g-t0-e17.mp4). The preview above plays it at twice that speed.

## How it works

```
┌────────────────────────────────────────┐                                ┌──────────────────────────────────┐
│ (1) AGENT                              │ ── the conversation so far ──► │ agent_proxy.py, port 11500       │
│ Claude Code runs the loop:             │ ◄── Qwen's next step ───────── │ → Ollama, port 11434: Qwen 3.8   │
│ observe → reason → act → verify        │                                └──────────────────────────────────┘
│ AGENTS.md, task.md, the recover skill  │
└───────┬────────────────────────▲───────┘
        │ a tool call (MCP):     │ the tool's answer:
        │ its name and arguments │ text and pictures
┌───────▼────────────────────────┴───────┐
│ (2) MCP SERVER   mcp_server.py         │
│ 23 tools: get_task, look_for, wam_act, │
│ watch, stop_wam, check_scene, cap_...  │
└───────┬────────────────────────▲───────┘
        │ HTTP, port 8900:       │ the answer
        │ method and arguments   │ as JSON
┌───────▼────────────────────────┴───────┐                                ┌──────────────────────────────────┐
│ (3) EXECUTION   robot/robot_server.py  │ ── pictures and sentence ────► │ policy server: GR00T N1.7, 8005  │
│ one thread steps the simulator, runs   │ ◄── the next arm movements ─── │ (or pi0.5 on port 8000)          │
│ the policy, the programs (CaP) and the │                                ├──────────────────────────────────┤
│ alerts: MISSED, DROPPED, stalled, ...  │ ── a picture, object words ──► │ SAM 3 server, port 8020          │
│                                        │ ◄── outlines of the objects ── │ finds named things in a picture  │
│ wam_act asks the policy server; the    │                                ├──────────────────────────────────┤
│ programs and the looking tools ask     │ ── arm posture now and goal ─► │ cuRobo server, port 8030         │
│ SAM 3 and cuRobo                       │ ◄── a collision-free path ──── │ plans arm moves around obstacles │
└───────┬────────────────────────▲───────┘                                └──────────────────────────────────┘
        │ one arm movement       │ camera pictures, depth,
        │ per control step       │ the arm's own state
┌───────▼────────────────────────┴───────┐
│ (4) ENVIRONMENT   LIBERO (MuJoCo)      │
│ arm, table, objects, cameras; it lives │
│ in the robot server's own process      │
└────────────────────────────────────────┘
```

Every connection has two arrows: what is asked, and what comes back. The four numbered boxes are those of the
pipeline picture on the GR00T 2 page. Box 4 can also be the mock world (no GPU) or the toy airplane in Isaac Sim;
the other boxes stay as they are.

### The loop inside the agent

Box 1 from the inside. Every tool call the agent makes belongs to one of four stages:

```
                                   ┌────────────────────────────────┐
                                   │ OBSERVE                        │
          ┌───────────────────────►│ get_task, get_image, look_for, ├────────────────────────┐
          │                        │ check_scene: what stands where │                        │
          │ not done: round again  └────────────────────────────────┘                        │
┌─────────┴──────────────────────┐                                    ┌──────────────────────▼─────────┐
│ VERIFY                         │                                    │ REASON                         │
│ watch: alerts while the arm    │             (1) AGENT              │ Qwen 3.8: what must be true at │
│ moves; stop_wam, check_scene:  │       Claude Code + Qwen 3.8       │ the end, and which tool call   │
│ does the goal hold?            │                                    │ comes next?                    │
└─────────▲──────────────────────┘                                    └──────────────────────┬─────────┘
          │                        ┌────────────────────────────────┐                        │
          │                        │ ACT                            │                        │
          └────────────────────────┤ wam_act: the policy moves, or  │◄───────────────────────┘
                                   │ a program: cap_set_aside, ...  │
                                   └────────────────────────────────┘
```

- The four stages are not written in code. Claude Code repeats one thing: it sends the conversation to Qwen, runs
  the tool call that comes back, and adds the tool's answer to the conversation. The order of the stages is asked
  of the model, in the "Loop" section of [agent/AGENTS.md](agent/AGENTS.md).
- What Verify sees is what the next round starts from. The run ends when Verify finds that the goal holds.

One run goes round like this:

1. **Observe.** `get_task`: the agent reads the task sentence from the robot server; its own prompt is only
   "Do the task." Then `get_image`, `look_for`, `check_scene`: it looks at the scene before anything moves.
2. **Reason.** It works out what must be true at the end, in terms of what `check_scene` reports.
3. **Act.** `wam_act`: it starts the policy with the sentence, word for word. The arm moves while the agent goes on.
4. **Verify.** `watch`: it looks again every few seconds, and the robot server adds alerts such as MISSED or
   DROPPED. `stop_wam`: it stops the policy when something went wrong or the goal seems reached, and compares
   `check_scene` with the goal.
5. **Round again, if the goal does not hold.** Reason: the `recover` skill says which repair fits. Act: a program
   such as `cap_set_aside` or `cap_pick_and_place`, and `wam_act` again where the policy can carry on. Verify:
   `check_scene`.

## What came out

| World | Cases | Policy alone | With the agent |
|---|---|---|---|
| LIBERO, cameras only | 20 failures of GR00T N1.7 | 0 of 20 | 6 of 20 (9 by LIBERO's rule) |
| LIBERO, cameras only | 16 failures of pi0.5 | 0 of 16 | 7 of 16 (9 by LIBERO's rule) |
| LIBERO, cameras only | 12 cases that pi0.5 solves alone | 12 of 12 | 11 of 12 (12 by LIBERO's rule) |
| Toy airplane, steps confirmed by the simulator | 20 new layouts | 4 of 20 | 20 of 20 |
| Toy airplane, steps measured with a depth camera | 20 other new layouts | | 18 of 20 |

- **LIBERO:** one run per case, at most 10 minutes. "With the agent" asks that the goal still holds at the end of
  the run; "LIBERO's rule" counts a run as soon as the goal is met once, which is how the policy alone was scored.
  In 11 of the 48 runs the agent said "done" when it was not. How the cases were chosen, what went wrong and
  what to keep in mind: [LIBERO.md](LIBERO.md).
- **Toy airplane:** the first row is the agent watching, stopping and repairing; in the second it gets no
  description of the scene from the simulator. A fixed script with the same checks does as well as the agent
  there ([PLANE.md](PLANE.md)).

## The toy airplane in Isaac Sim

The assembly demo on the GR00T 2 page, much reduced: one Franka arm in Isaac Sim, a small learned policy (and
GR00T N1.7, fine-tuned here), the same kind of programs, and Qwen 3.8 as the agent.

![The agent stops the policy when it takes the drill instead of the wing, puts the drill back, and the airplane gets assembled](media/demo_plane-5103.gif)

One run, layout 5103, played here at eight times its speed. The policy does each step from one sentence: body
on the wheel base, tail screw, tighten it with the drill, drill back. At "put the top wing on the airplane body"
it takes the drill instead. The agent sees it, stops the policy, puts the drill back with a program and gives the
step to the policy again; then come the wing screw, the tightening and a last tug at the wing. The run took 423
seconds. Full video (6 min 26 s): [media/demo_plane-5103.mp4](media/demo_plane-5103.mp4).

The numbers are in the table above. Write-up and how to run it: [PLANE.md](PLANE.md). One page:
[SUMMARY.md](SUMMARY.md).

## Run it: the mock world, no GPU

Python 3.10+.

    uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt   # once
    .venv/bin/python robot/robot_server.py --world mock    # terminal 1
    cd agent && claude                                 # terminal 2, then: "Do the task."

Approve the `robot` MCP server when asked. `agent/.mcp.json` starts it with `.venv/bin/python`.
Codex and other MCP agents work too: point them at `mcp_server.py` and give them `agent/AGENTS.md`.

No LLM at hand? `.venv/bin/python test_loop.py` plays a scripted agent through the same MCP tools.
`test_tools.py` calls every tool once, on any world, and marks the ones that break.
Restart the robot server to reset the world.

While it runs, from a third terminal:

    curl localhost:8900/eval      # ground truth, which the agent is not given
    curl -H 'Content-Type: application/json' -d '{"method":"disturb","args":{"name":"blue block"}}' localhost:8900

Each run leaves tool calls, events and camera frames in `runs/`.

## Run it on LIBERO

Uses the `openpi-pytorch` repo as is: its policy server, LIBERO checkout and Python 3.8 simulator venv.
The first line of each block starts in the folder named in its comment.

    # terminal 1, from openpi-pytorch/: policy on GPU 0
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/serve.py --config pi05_libero --host 127.0.0.1 --noise-scale 0

    # terminal 2, from robot-use-agent/: simulator, rendering on GPU 1
    ./run_libero.sh --case ketchup                     # or: --suite libero_goal --task-id 1

    # terminal 3, from robot-use-agent/
    cd agent && claude                                 # then: "Do the task."

Or, instead of Claude, a local model through Ollama, stopped after 10 minutes:

    printf 'FROM qwen3.8:latest\nPARAMETER num_ctx 65536\n' > tmp/Modelfile.agent
    ollama create qwen3.8-agent -f tmp/Modelfile.agent                              # once
    ./run_agent_qwen.sh > runs/agent-NAME.jsonl
    python3 read_agent_log.py runs/agent-NAME.jsonl                                 # what it said and did
    .venv/bin/python make_run_video.py runs/agent-NAME.jsonl runs/ROBOT_RUN_FOLDER runs/agent-NAME.mp4

`qwen3.8-agent` is `qwen3.8:latest` with its reading window capped at 65536 tokens, which keeps the model on the GPUs.
Set `OPENPI=/path/to/openpi-pytorch` if it is not in `~/Desktop`, and `SIM_GPU` to render elsewhere.

Three options of `./run_libero.sh` bring the setup closer to GR00T 2's:

| Option | What it changes | Needs |
|---|---|---|
| `--cameras` | objects are found by SAM 3 in four depth cameras, not read from the simulator | `robot/sam3_server.py`, port 8020 |
| `--curobo` | long arm moves are planned around obstacles, not made in straight lines | `robot/curobo_server.py`, port 8030 |
| `--policy groot --policy-port 8005` | GR00T N1.7 drives instead of pi0.5 | `robot/groot_server.py` and the Isaac-GR00T repo |

How to set each of them up, the recorded failure cases (`./run_case.sh ketchup`), and why there is a proxy in
front of Ollama: [LIBERO.md](LIBERO.md).

## Tools the agent has

| Kind | Tools |
|---|---|
| Policy | `wam_act`, `watch`, `stop_wam` |
| Observe | `get_task`, `get_image`, `look_for`, `mark_place`, `view_from_above`, `check_scene`, `localize_object`, `get_robot_state` |
| Repair programs | `cap_set_aside`, `cap_pick_and_place`, `cap_open_drawer`, `cap_close_drawer`, `move_home`, `approach_object` |
| Its own programs | `run_program`, `saved_programs`, `run_saved_program` |
| Single moves | `move_to_pose`, `move_to_joints`, `set_gripper` |

- The programs are in `robot/cap_programs.py`. They stay locked until the policy has had a try.
- What works best after a failure is to restore the start: `cap_set_aside` puts the object back where it stood and
  brings the arm home joint by joint. The policy then sees a scene it knows, and often finishes by itself.
- `run_program` runs a short Python program the agent writes, in a sandbox (`robot/cap_sandbox.py`) with the robot
  commands only and limits on moves and time. One that worked can be saved in `agent/programs/` and used again.
- Without `--cameras`, `check_scene` and the programs use exact positions and shapes from the simulator.
- What no program can do yet: pull open a drawer close to the table (pushing it shut works), open or close the
  microwave door, or grasp something that lies wedged against a wall.

## What matches GR00T 2 and what does not

| Here | In the GR00T 2 description |
|---|---|
| `wam_act`, `watch`, `stop_wam` | policy runs while the agent monitors and can stop it |
| agent repairs the scene, then hands back | the same |
| repair programs written by hand, plus ones the agent writes and saves | skills learned with ASPIRE |
| SAM 3 on four depth cameras (`--cameras`) | SAM3 perception |
| cuRobo for the long moves (`--curobo`), straight lines for the last centimetres | cuRobo motion planning |
| pi0.5 or GR00T N1.7 (action models) | GR00T 2 world action model |
| one arm, LIBERO simulator | two arms, real robot |

`watch` is an addition of this design: an LLM cannot stare at a video stream, so it waits for
an event (stall, empty gripper, timeout) or a few seconds, then looks.

The sim keeps running while the agent thinks. If it reacts too slowly, lower `--hz`.

## Step through it

Three small pipelines for VS Code's debugger, each with its own README:

| Pipeline | What it shows |
|---|---|
| [study/lying_can](study/lying_can/README.md) | how the cameras find a can and tell that it lies down: SAM 3 outline, depth, 3D points, lean |
| [study/pick_and_place](study/pick_and_place/README.md) | one program, `cap_pick_and_place`, line by line on a staged scene |
| [study/full_pipeline](study/full_pipeline/README.md) | every process of a whole run under the debugger, and a live view of the run in the browser |

## Where things are

| Path | What |
|---|---|
| `agent/` | what the agent is given: `AGENTS.md` (the loop), `task.md`, the `recover` skill. `agent_plane*/` for the airplane |
| `mcp_server.py`, `mcp_plane.py` | the agent's tools |
| `run_agent_qwen.sh`, `agent_proxy.py` | Qwen 3.8 through Ollama as the agent |
| `robot/robot_server.py` | owns the simulator: tools, the policy job, alerts |
| `robot/libero_world.py`, `camera_world.py`, `perception.py` | LIBERO, and the same world seen through cameras |
| `robot/cap_programs.py`, `cap_sandbox.py`, `arm_planner.py` | the repair programs, the sandbox for the agent's own programs, path planning |
| `robot/groot_server.py`, `sam3_server.py`, `curobo_server.py` | the helper servers |
| `robot/plane_*.py`, `train/` | the toy airplane, its policy and the training |
| `eval/`, `run_case.sh`, `run_plane_case.sh` | case lists, single runs and batches |
| `study/` | the pipelines to step through |
| `media/` | the two demo videos |

## Experiments worth running

- Policy alone against policy plus agent, over the same seeds, scored with `/eval`.
- `--slips 0|1|2` and `disturb`: which failures does the agent notice, and how late?
- `--no-oracle`: how much of the recovery depended on perfect object positions?
- Remove `move_to_pose` and `set_gripper`: how far does re-prompting alone get?

## Another policy

A policy is any object with `reset()` and `action(prompt) -> 7 numbers`; see `Pi05Policy` and `GrootPolicy` in
`robot/libero_world.py`.
