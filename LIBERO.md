# LIBERO: setup, cases and results

The detail behind the LIBERO part of [README.md](README.md): the optional servers, the proxy in front of Ollama,
the recorded failures, and what came out with Qwen 3.8 as the agent. The toy airplane has its own write-up,
[PLANE.md](PLANE.md).

## Finding objects with cameras instead of the simulator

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

## Planning arm paths with cuRobo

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

## GR00T N1.7 instead of pi0.5

Uses the `Isaac-GR00T` repo and its LIBERO weights as they are. `robot/groot_server.py` speaks the same protocol as the
pi0.5 server, so only the port and the name of the policy change:

    CUDA_VISIBLE_DEVICES=1 ~/Desktop/Isaac-GR00T/.venv/bin/python robot/groot_server.py --port 8005
    ./run_libero.sh --suite libero_10 --task-id 8 --policy groot --policy-port 8005 --cameras --curobo

The weights on this machine are for `libero_10`, the ten long tasks. Its recorded failures are in `eval/cases_groot.json`.

## Qwen 3.8 through Ollama

`qwen3.8-agent` is `qwen3.8:latest` with its reading window capped at 65536 tokens. The cap keeps the model on the
GPUs. Ollama's default window is 262144 tokens on this PC; with it the model needs 37 GB instead of 21, so next to
the other servers 30 % of it runs on the CPU, and it writes 17.8 instead of 98.5 tokens per second (measured on
28 December 2026).

## Why there is a proxy in front of Ollama

Qwen 3.8 can reuse what it has already read only if the new request starts with exactly the same text as the last one.
Claude Code writes earlier messages slightly differently each time, so every step reread the whole conversation: 24000
to 32000 tokens, 20 to 29 seconds. `agent_proxy.py` (port 11500, started by `run_agent_qwen.sh`) makes the earlier
part identical again; a step now takes 1 to 6 seconds. The proxy does two more things:

- **It ends endless thinking.** Qwen sometimes thought for up to 158 seconds. After 9000 characters (about 40 seconds)
  the answer is cut, and the model is asked again with the end of its own thoughts and thinking switched off.
- **It wakes Ollama up.** After one such cut Ollama stopped answering altogether. The proxy now waits a second before
  asking again. If nothing comes for 120 seconds, it has the model loaded anew and writes STUCK in its output.
  A run in which that happened, or without any tool call, says nothing about the agent: repeat it.
- **The limit on thinking is a setting.** `THINK_CHARS=...` in front of the command sets another limit than 9000,
  and `THINK_CHARS=0` switches thinking off, which [study/full_pipeline](study/full_pipeline/README.md) does to
  shorten the pauses between the agent's steps. A low limit such as 1500 is not reliable: asking again after a
  cut failed once in three tries (29 December 2026).

Two more things to know:

- The JAX openpi server will not work here: it sends metadata on connect, which this client does not expect.
- `disturb` is not implemented for LIBERO.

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

## Results with Qwen 3.8 as the agent (22 December 2026, at most 10 minutes per run)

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

## Results with cameras only (night to 23 December 2026)

Now without the simulator's positions: SAM 3 finds the objects, cuRobo plans the long moves, Qwen 3.8 is the agent.
One run per case, at most 10 minutes. The code was frozen before these runs (tags `frozen-1`, `frozen-2`).

| Cases | Policy alone | With the agent | By LIBERO's rule | Said "done" wrongly | Median time when solved |
|---|---|---|---|---|---|
| 20 failures of GR00T N1.7, long tasks | 0 of 20 | 6 of 20 | 9 of 20 | 6 | 348 s |
| 16 failures of pi0.5, all kinds | 0 of 16 | 7 of 16 | 9 of 16 | 4 | 205 s |
| 12 cases that pi0.5 solves alone | 12 of 12 | 11 of 12 | 12 of 12 | 1 | 90 s |

"With the agent" asks that the goal still holds at the end of the run. LIBERO itself stops at the first moment the goal
is met, and "policy alone" was scored that way, so "LIBERO's rule" is the fair comparison. GR00T alone solves 177 of 200
episodes of the ten long tasks; three of its 23 failures were used to improve the tools, the other 20 are in the table.

How the 11 wrong "done" came about:

| Why | Runs |
|---|---|
| on the right plate, but more than 3 cm from its middle, which LIBERO does not accept | `H1-g-t4-e14`, `P1-10-t4-e13` |
| still in the gripper, or the hand still on it | `H1-g-t4-e7`, `P1-object-t0-e47`, `P1-spatial-t1-e48` |
| lying on the edge of the plate | `P1-spatial-t3-e40` |
| took the ketchup for tomato sauce | `H1-g-t0-e18` |
| "right of the plate" taken from the robot's side instead of the picture's | `H1-g-t6-e3` |
| `check_scene` still listed things as on the stove that no camera saw any more | `H1-g-t8-e5` |
| book in the caddy, but the simulator does not confirm the compartment | `H1-g-t5-e15` |
| plate pushed past the goal, which had been met on the way | `E1-easy-goal-t5-e48` |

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
