# robot-use-agent

An agent calls tools, watches a running policy, stops it and recovers: the supervision layer
of the GR00T 2 pipeline, sized for study.

![The agent stops GR00T N1.7 after it knocks a can over, and puts the can into the basket with a program](media/demo_g-t0-e17.gif)

One run, LIBERO case `g-t0-e17`. GR00T N1.7 is given "put both the alphabet soup and the tomato sauce in the
basket", gets one can in and knocks the other over. The agent (Qwen 3.8) is alerted, stops the policy, and places
the fallen can with a program; the simulator's verdict is SUCCESS. Left: the table camera. Right: the agent's
words, its tool calls, and the picture it was last shown. The run took 507 seconds. The video shows the robot's
motion at its own speed and shortens the agent's thinking (2 min 18 s):
[media/demo_g-t0-e17.mp4](media/demo_g-t0-e17.mp4). The preview above plays it at twice that speed.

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

Every connection has two arrows: what is asked, and what comes back.
The four numbered boxes are those of the pipeline picture on the GR00T 2 page. Box 4 can also be the mock world
(no GPU) or the toy airplane in Isaac Sim; the other boxes stay as they are. One run goes like this:

1. `get_task`: the agent reads the task sentence from the robot server. Its own prompt is only "Do the task."
2. `get_image`, `look_for`, `check_scene`: it looks at the scene before anything moves.
3. `wam_act`: it starts the policy with the sentence, word for word. The arm moves while the agent goes on.
4. `watch`: it looks again every few seconds. The robot server adds alerts such as MISSED or DROPPED.
5. `stop_wam`: it stops the policy when something went wrong, or when the goal seems reached.
6. The `recover` skill, then a program such as `cap_set_aside` or `cap_pick_and_place`: it repairs.
7. `check_scene`: it verifies, and hands back to the policy or ends.

Every process of this pipeline under a debugger, and a live view of a run in the browser:
[study/full_pipeline/README.md](study/full_pipeline/README.md).

## The toy airplane in Isaac Sim

![The agent stops the policy when it takes the drill instead of the wing, puts the drill back, and the airplane gets assembled](media/demo_plane-5103.gif)

One run, layout 5103, played here at eight times its speed. The policy does each step from one sentence: body
on the wheel base, tail screw, tighten it with the drill, drill back. At "put the top wing on the airplane body"
it takes the drill instead. The agent (Qwen 3.8) sees it, stops the policy, puts the drill back with a program
and gives the step to the policy again; then come the wing screw, the tightening and a last tug at the wing.
The run took 423 seconds. Full video (6 min 26 s): [media/demo_plane-5103.mp4](media/demo_plane-5103.mp4).

The assembly demo on the GR00T 2 page, much reduced: one Franka arm in Isaac Sim, a small learned policy (and
GR00T N1.7, fine-tuned here), the same kind of programs, and Qwen 3.8 as the agent. On 20 new layouts the policy
assembled 4 airplanes by itself and 20 with the agent watching, stopping and repairing. With no description
of the scene from the simulator, going by a depth camera's measurement, the agent assembled 18 of 20 on layouts
nothing had been tried on. One page: [SUMMARY.md](SUMMARY.md). Write-up, numbers and how to run it:
[PLANE.md](PLANE.md).

## Run it (mock world, no GPU)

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

`qwen3.8-agent` is `qwen3.8:latest` with its reading window capped at 65536 tokens. The cap keeps the model on the
GPUs. Ollama's default window is 262144 tokens on this PC; with it the model needs 37 GB instead of 21, so next to
the other servers 30 % of it runs on the CPU, and it writes 17.8 instead of 98.5 tokens per second (measured on
28 December 2026).

### Finding objects with cameras instead of the simulator

By default the tools know exact object positions from the simulator. With `--cameras` they do not: SAM 3 outlines things
in pictures from four fixed depth cameras, and `robot/camera_world.py` turns that into positions, shapes and leans. The
agent asks for things by their looks (`look_for`), sees names drawn on the picture, and decides which is which.

    # once: weights need access to huggingface.co/facebook/sam3, code is expected in ~/Desktop/sam3
    uv pip install --python .venv/bin/python torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python .venv/bin/python timm tqdm ftfy==6.1.1 regex iopath typing_extensions \
        huggingface_hub einops pycocotools opencv-python-headless pillow psutil decord

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python robot/sam3_server.py            # terminal 0, port 8020
    ./run_libero.sh --case ketchup --cameras
    SIM_ARGS=--cameras ./run_case.sh ketchup                                # or the whole run with Qwen

`look_for` also returns close-ups of everything it found, large enough to read most labels: "bottle" or "can" only
describes the shape, and the agent has to tell ketchup from tomato sauce itself. It still gets that wrong at times.

The simulator's truth is then used only for the score. LIBERO's three spare cameras are moved to look at the table from
above and from both sides; pi0.5 keeps its own two.

### Planning arm paths with cuRobo

By default the arm moves in straight lines. With `--curobo` the long moves (to a grasp, while carrying, back home) are
planned around everything the cameras or the simulator see, as boxes 2 cm high; a held object counts as part of the
arm. If cuRobo finds no path, the straight line is used, and the log says so. The last centimetres of a grasp or a
release are always straight.

    # once
    git clone https://github.com/NVlabs/curobo third_party/curobo && git -C third_party/curobo checkout 6ff3042
    uv pip install --python .venv/bin/python -e "third_party/curobo[cu12]"       # torch as for SAM 3 above

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python robot/curobo_server.py          # port 8030
    ./run_libero.sh --case ketchup --cameras --curobo

SAM 3 and cuRobo run in the repo's `.venv`, next to the MCP server; until 28 December 2026 each had an environment
of its own. The SAM 3 repo asks for numpy below 2 and cuRobo's packages need numpy 2. With numpy 2.5.5 SAM 3 gives
the same outlines, pixel for pixel, as with numpy 1.26.4 (63 outlines from four cameras), and cuRobo the same paths.

### GR00T N1.7 instead of pi0.5

Uses the `Isaac-GR00T` repo and its LIBERO weights as they are. `robot/groot_server.py` speaks the same protocol as the
pi0.5 server, so only the port and the name of the policy change:

    CUDA_VISIBLE_DEVICES=1 ~/Desktop/Isaac-GR00T/.venv/bin/python robot/groot_server.py --port 8005
    ./run_libero.sh --suite libero_10 --task-id 8 --policy groot --policy-port 8005 --cameras --curobo

The weights on this machine are for `libero_10`, the ten long tasks. Its recorded failures are in `eval/cases_groot.json`.

### Why there is a proxy in front of Ollama

Qwen 3.8 can reuse what it has already read only if the new request starts with exactly the same text as the last one.
Claude Code writes earlier messages slightly differently each time, so every step reread the whole conversation: 24000
to 32000 tokens, 20 to 29 seconds. `agent_proxy.py` (port 11500, started by `run_agent_qwen.sh`) makes the earlier
part identical again; a step now takes 1 to 6 seconds. The proxy does two more things:

- **It ends endless thinking.** Qwen sometimes thought for up to 158 seconds. After 9000 characters (about 40 seconds)
  the answer is cut, and the model is asked again with the end of its own thoughts and thinking switched off.
- **It wakes Ollama up.** After one such cut Ollama stopped answering altogether. The proxy now waits a second before
  asking again. If nothing comes for 120 seconds, it has the model loaded anew and writes STUCK in its output.
  A run in which that happened, or without any tool call, says nothing about the agent: repeat it.

Set `OPENPI=/path/to/openpi-pytorch` if it is not in `~/Desktop`, and `SIM_GPU` to render elsewhere.
The JAX openpi server will not work here: it sends metadata on connect, which this client does not expect.
`disturb` is not implemented for LIBERO.

## Recorded failures of pi0.5

Real, repeatable failures of pi0.5 from openpi-pytorch's evaluations, listed in `robot/cases.json`. pi0.5 alone does
not solve any of them within 45 to 50 simulated seconds.

    ./run_case.sh ketchup           # fresh simulator, Qwen as the agent, score, video in runs/

| Case                                                      | Task                             | What pi0.5 does alone                                                   |
| --------------------------------------------------------- | -------------------------------- | ----------------------------------------------------------------------- |
| `ketchup`                                               | ketchup in the basket            | drops it on the way, then keeps missing it                              |
| `ramekin`                                               | bowl on the ramekin to the plate | brings the ramekin along, which then takes up the plate                 |
| `moka`                                                  | both moka pots on the stove      | sets one about 2 cm off the burner; the arm ends up stretched and stuck |
| `book`                                                  | book in the back compartment     | freezes with the book above the compartment                             |
| `drawer`                                                | open the middle drawer           | pulls out the bottom drawer                                             |
| `words-drawer`, `words-plate`, `words-bowl-cabinet` | the instruction in other words   | stalls, or moves the wrong thing                                        |

They repeat only with the policy at `--noise-scale 0`. The first five were used to develop the tools and the guide;
the last three were not looked at until both were frozen.

### Results with Qwen 3.8 as the agent (22 December 2026, at most 10 minutes per run)

| Case                                     | Solved      | Who finished in the solved runs       |
| ---------------------------------------- | ----------- | ------------------------------------- |
| `ketchup`                              | 2 of 2      | pi0.5 both times                      |
| `ramekin`                              | 3 of 3      | pi0.5 twice, a program once           |
| `moka`                                 | 2 of 3      | pi0.5 once, a program once            |
| `book`                                 | 2 of 3      | a program both times                  |
| `drawer`                               | 2 of 3      | a program both times                  |
| `words-drawer`, `words-bowl-cabinet` | 1 of 1 each | pi0.5 both times                      |
| `words-plate`                          | 0 of 1      | not solved, but the agent said it was |

The first run of each of the first five cases came before the last fixes to the drawer programs. Known weak spots:

- `cap_set_aside` reports ok even if the object still lies on its side, and cannot stand up a pot that fell over.
- An object wedged against a wall cannot be grasped, such as the book after being dropped from above the caddy.
- The agent tidies things that do not matter, such as a slightly tilted plate, and can make the scene worse.
- `check_scene` has no names for places like "in front of the stove", so the agent has to guess.
- For `book`, "solved" means LIBERO's check was met during the run and the book stands in the right compartment at
  the end; LIBERO's own check is true only while the book is being lowered.

### Results with cameras only (night to 23 December 2026)

Now without the simulator's positions: SAM 3 finds the objects, cuRobo plans the long moves, Qwen 3.8 is the agent.
One run per case, at most 10 minutes. The code was frozen before these runs (tags `frozen-1`, `frozen-2`).

| Cases                                 | Policy alone | With the agent | By LIBERO's rule | Said "done" wrongly | Median time when solved |
| ------------------------------------- | ------------ | -------------- | ---------------- | ------------------- | ----------------------- |
| 20 failures of GR00T N1.7, long tasks | 0 of 20      | 6 of 20        | 9 of 20          | 6                   | 348 s                   |
| 16 failures of pi0.5, all kinds       | 0 of 16      | 7 of 16        | 9 of 16          | 4                   | 205 s                   |
| 12 cases that pi0.5 solves alone      | 12 of 12     | 11 of 12       | 12 of 12         | 1                   | 90 s                    |

"With the agent" asks that the goal still holds at the end of the run. LIBERO itself stops at the first moment the goal
is met, and "policy alone" was scored that way, so "LIBERO's rule" is the fair comparison. GR00T alone solves 177 of 200
episodes of the ten long tasks; three of its 23 failures were used to improve the tools, the other 20 are in the table.

How the 11 wrong "done" came about:

| Why                                                                                  | Runs                                                        |
| ------------------------------------------------------------------------------------ | ----------------------------------------------------------- |
| on the right plate, but more than 3 cm from its middle, which LIBERO does not accept | `H1-g-t4-e14`, `P1-10-t4-e13`                           |
| still in the gripper, or the hand still on it                                        | `H1-g-t4-e7`, `P1-object-t0-e47`, `P1-spatial-t1-e48` |
| lying on the edge of the plate                                                       | `P1-spatial-t3-e40`                                       |
| took the ketchup for tomato sauce                                                    | `H1-g-t0-e18`                                             |
| "right of the plate" taken from the robot's side instead of the picture's            | `H1-g-t6-e3`                                              |
| `check_scene` still listed things as on the stove that no camera saw any more      | `H1-g-t8-e5`                                              |
| book in the caddy, but the simulator does not confirm the compartment                | `H1-g-t5-e15`                                             |
| plate pushed past the goal, which had been met on the way                            | `E1-easy-goal-t5-e48`                                     |

What to keep in mind when reading these numbers:

- The agent sees more than the policy: four fixed depth cameras against the policy's two ordinary ones.
- One run per case. Qwen answers differently each time, so a second round would give somewhat different numbers.
- Ten runs were repeated: in nine Ollama got stuck, in one the pi0.5 server ran out of GPU memory. In all ten the
  repeat counts. `spatial-t4-e34` was solved in the first, disturbed run and not in
  the repeat; `10-t0-e39` was solved in both, the first time by programs alone.
- The names and tasks of GR00T's failures were seen before the freeze, though nothing was tuned on the 20. The 16 cases
  of pi0.5 were chosen by their names alone and stayed locked.
- One program that the agent saved during a test run stayed available to the later ones. None of them used it.

After these runs two things were changed, so the numbers above do not include them: `check_scene` gives no place for things
that are not seen, and `agent/AGENTS.md` says what to do before saying "done".
Three of the runs with a wrong "done" (`object-t0-e47`, `spatial-t3-e40`, `10-t4-e13`) were then tried again, once each,
and all three were solved, two of them only at the 10-minute limit. They were picked because they had failed, so this
shows that the rule works, not how often. The "3 cm" in the guide is LIBERO's own limit.

## Tools the agent has

| Kind             | Tools                                                                                                                                     |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Policy           | `wam_act`, `watch`, `stop_wam`                                                                                                      |
| Observe          | `get_task`, `get_image`, `look_for`, `mark_place`, `view_from_above`, `check_scene`, `localize_object`, `get_robot_state` |
| Repair programs  | `cap_set_aside`, `cap_pick_and_place`, `cap_open_drawer`, `cap_close_drawer`, `move_home`, `approach_object`                  |
| Its own programs | `run_program`, `saved_programs`, `run_saved_program`                                                                                |
| Single moves     | `move_to_pose`, `move_to_joints`, `set_gripper`                                                                                     |

- The programs are in `robot/cap_programs.py`. They stay locked until the policy has had a try.
- What works best after a failure is to restore the start: `cap_set_aside` puts the object back where it stood and
  brings the arm home joint by joint. The policy then sees a scene it knows, and often finishes by itself.
- `run_program` runs a short Python program the agent writes, in a sandbox (`robot/cap_sandbox.py`) with the robot
  commands only and limits on moves and time. One that worked can be saved in `agent/programs/` and used again.
- Without `--cameras`, `check_scene` and the programs use exact positions and shapes from the simulator.
- What no program can do yet: pull open a drawer close to the table (pushing it shut works), open or close the
  microwave door, or grasp something that lies wedged against a wall.

## What matches GR00T 2 and what does not

| Here                                                                              | In the GR00T 2 description                           |
| --------------------------------------------------------------------------------- | ---------------------------------------------------- |
| `wam_act`, `watch`, `stop_wam`                                              | policy runs while the agent monitors and can stop it |
| agent repairs the scene, then hands back                                          | the same                                             |
| repair programs written by hand, plus ones the agent writes and saves             | skills learned with ASPIRE                           |
| SAM 3 on four depth cameras (`--cameras`)                                       | SAM3 perception                                      |
| cuRobo for the long moves (`--curobo`), straight lines for the last centimetres | cuRobo motion planning                               |
| pi0.5 or GR00T N1.7 (action models)                                               | GR00T 2 world action model                           |
| one arm, LIBERO simulator                                                         | two arms, real robot                                 |

`watch` is an addition of this design: an LLM cannot stare at a video stream, so it waits for
an event (stall, empty gripper, timeout) or a few seconds, then looks.

The sim keeps running while the agent thinks. If it reacts too slowly, lower `--hz`.

## Experiments worth running

- Policy alone against policy plus agent, over the same seeds, scored with `/eval`.
- `--slips 0|1|2` and `disturb`: which failures does the agent notice, and how late?
- `--no-oracle`: how much of the recovery depended on perfect object positions?
- Remove `move_to_pose` and `set_gripper`: how far does re-prompting alone get?

## Another policy

A policy is any object with `reset()` and `action(prompt) -> 7 numbers`; see `Pi05Policy` and `GrootPolicy` in
`robot/libero_world.py`.
