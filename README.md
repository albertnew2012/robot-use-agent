# robot-use-agent

An agent calls tools, watches a running policy, stops it and recovers: the supervision layer
of the GR00T 2 pipeline, sized for study.

```
agent (Claude Code) --MCP--> mcp_server.py --HTTP--> robot/robot_server.py --> world + policy
   agent/*.md                 tools                  one simulator thread      mock | LIBERO + pi0.5
```

## Run it (mock world, no GPU)

Python 3.10+.

    uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt   # once
    .venv/bin/python robot/robot_server.py --world mock    # terminal 1
    cd agent && claude                                 # terminal 2, then: "Do the task."

Approve the `robot` MCP server when asked. `agent/.mcp.json` starts it with `.venv/bin/python`.
Codex and other MCP agents work too: point them at `mcp_server.py` and give them `agent/AGENTS.md`.

No LLM at hand? `.venv/bin/python test_loop.py` plays a scripted agent through the same MCP tools.
Restart the robot server to reset the world.

While it runs, from a third terminal:

    curl localhost:8900/eval      # ground truth, which the agent is not given
    curl -H 'Content-Type: application/json' -d '{"method":"disturb","args":{"name":"blue block"}}' localhost:8900

Each run leaves tool calls, events and camera frames in `runs/`.

## Run it on LIBERO with pi0.5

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

### Finding objects with cameras instead of the simulator

By default the tools know exact object positions from the simulator. With `--cameras` they do not: SAM 3 outlines things
in pictures from four fixed depth cameras, and `robot/camera_world.py` turns that into positions, shapes and leans. The
agent asks for things by their looks (`look_for`), sees names drawn on the picture, and decides which is which.

    # once: weights need access to huggingface.co/facebook/sam3, code is expected in ~/Desktop/sam3
    uv venv --python 3.12 .venv-sam3
    uv pip install --python .venv-sam3/bin/python torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python .venv-sam3/bin/python timm "numpy<2" tqdm ftfy==6.1.1 regex iopath typing_extensions \
        huggingface_hub einops pycocotools opencv-python-headless pillow psutil decord

    CUDA_VISIBLE_DEVICES=1 .venv-sam3/bin/python robot/sam3_server.py       # terminal 0, port 8020
    ./run_libero.sh --case ketchup --cameras
    SIM_ARGS=--cameras ./run_case.sh ketchup                                # or the whole run with Qwen

The simulator's truth is then used only for the score. LIBERO's three spare cameras are moved to look at the table from
above and from both sides; pi0.5 keeps its own two.

Set `OPENPI=/path/to/openpi-pytorch` if it is not in `~/Desktop`, and `SIM_GPU` to render elsewhere.
The JAX openpi server will not work here: it sends metadata on connect, which this client does not expect.
`disturb` is not implemented for LIBERO.

## Recorded failures of pi0.5

Real, repeatable failures of pi0.5 from openpi-pytorch's evaluations, listed in `robot/cases.json`. pi0.5 alone does
not solve any of them within 45 to 50 simulated seconds.

    ./run_case.sh ketchup           # fresh simulator, Qwen as the agent, score, video in runs/

| Case | Task | What pi0.5 does alone |
|---|---|---|
| `ketchup` | ketchup in the basket | drops it on the way, then keeps missing it |
| `ramekin` | bowl on the ramekin to the plate | brings the ramekin along, which then takes up the plate |
| `moka` | both moka pots on the stove | sets one about 2 cm off the burner; the arm ends up stretched and stuck |
| `book` | book in the back compartment | freezes with the book above the compartment |
| `drawer` | open the middle drawer | pulls out the bottom drawer |
| `words-drawer`, `words-plate`, `words-bowl-cabinet` | the instruction in other words | stalls, or moves the wrong thing |

They repeat only with the policy at `--noise-scale 0`. The first five were used to develop the tools and the guide;
the last three were not looked at until both were frozen.

### Results with Qwen 3.8 as the agent (22 December 2026, at most 10 minutes per run)

| Case | Solved | Who finished in the solved runs |
|---|---|---|
| `ketchup` | 2 of 2 | pi0.5 both times |
| `ramekin` | 3 of 3 | pi0.5 twice, a program once |
| `moka` | 2 of 3 | pi0.5 once, a program once |
| `book` | 2 of 3 | a program both times |
| `drawer` | 2 of 3 | a program both times |
| `words-drawer`, `words-bowl-cabinet` | 1 of 1 each | pi0.5 both times |
| `words-plate` | 0 of 1 | not solved, but the agent said it was |

The first run of each of the first five cases came before the last fixes to the drawer programs. Known weak spots:

- `cap_set_aside` reports ok even if the object still lies on its side, and cannot stand up a pot that fell over.
- An object wedged against a wall cannot be grasped, such as the book after being dropped from above the caddy.
- The agent tidies things that do not matter, such as a slightly tilted plate, and can make the scene worse.
- `check_scene` has no names for places like "in front of the stove", so the agent has to guess.
- For `book`, "solved" means LIBERO's check was met during the run and the book stands in the right compartment at
  the end; LIBERO's own check is true only while the book is being lowered.

## Tools the agent has

| Kind | Tools |
|---|---|
| Policy | `wam_act`, `watch`, `stop_wam` |
| Observe | `get_task`, `get_image`, `check_scene`, `localize_object`, `get_robot_state` |
| Repair programs | `cap_set_aside`, `cap_pick_and_place`, `cap_open_drawer`, `cap_close_drawer`, `move_home`, `approach_object` |
| Single moves | `move_to_pose`, `set_gripper` |

- The programs are in `robot/cap_programs.py`. They stay locked until the policy has had a try.
- What works best after a failure is to restore the start: `cap_set_aside` puts the object back where it stood and
  brings the arm home joint by joint. The policy then sees a scene it knows, and often finishes by itself.
- `check_scene` and the programs use exact positions and shapes from the simulator. On a real robot these would have
  to come from cameras.

## What matches GR00T 2 and what does not

| Here | In the GR00T 2 description |
|---|---|
| `wam_act`, `watch`, `stop_wam` | policy runs while the agent monitors and can stop it |
| agent repairs the scene, then hands back | the same |
| repair programs written by hand | skills learned with ASPIRE |
| `check_scene`, `localize_object` read simulator truth | SAM3 perception |
| straight-line moves, joint-space home, grasps planned on true shapes | cuRobo motion planning |
| pi0.5 (action model) | GR00T 2 world action model |
| one arm, LIBERO simulator | two arms, real robot |

`watch` is an addition of this design: an LLM cannot stare at a video stream, so it waits for
an event (stall, empty gripper, timeout) or a few seconds, then looks.

The sim keeps running while the agent thinks. If it reacts too slowly, lower `--hz`.

## Experiments worth running

- Policy alone against policy plus agent, over the same seeds, scored with `/eval`.
- `--slips 0|1|2` and `disturb`: which failures does the agent notice, and how late?
- `--no-oracle`: how much of the recovery depended on perfect object positions?
- Remove `move_to_pose` and `set_gripper`: how far does re-prompting alone get?

## Another policy

A policy is any object with `reset()` and `action(prompt) -> 7 numbers` (see `Pi05Policy`).
A GR00T N1.7 client would go there, with its own observation and action mapping.
