# Summary: the toy airplane with an agent, Dec 23 to 26

The aim was to rebuild, small, the agent demo on NVIDIA's GR00T 2 page (`agentic_assembly_plane.mp4`): a language
model watches a learned policy assemble a toy airplane, stops it when it goes wrong, repairs the scene with
programs and hands back. Everything runs on this desktop (two RTX 3090). Details, numbers and commands are in
[PLANE.md](PLANE.md); the earlier work on LIBERO is in [README.md](README.md) and [LIBERO.md](LIBERO.md).

## What was built

| Part           | What it is                                                                                                                                                       | Where                                                                                    |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| The task       | a Franka arm, a toy airplane of five kinds of part, eight steps (body, screw, tighten, drill back, wing, screw, tighten, drill back) in Isaac Sim                | [robot/plane_world.py](robot/plane_world.py), [robot/plane_parts.py](robot/plane_parts.py) |
| Programs       | each step, the repairs and a pull check, written as code over exact positions                                                                                    | [robot/plane_programs.py](robot/plane_programs.py)                                        |
| A small policy | 25 million weights, two cameras in, hand motion out, trained here on scripted demonstrations plus seven rounds in which programs took over where it failed       | [robot/small_policy.py](robot/small_policy.py), [train/](train/)                           |
| GR00T N1.7     | fine-tuned on the same recordings on one 24 GB card                                                                                                              | [train/finetune_groot_24gb.py](train/finetune_groot_24gb.py)                              |
| The agent      | Qwen 3.8 on this machine (Ollama), run by Claude Code as the harness, 17 tools over MCP, a guide and a recovery skill                                            | [mcp_plane.py](mcp_plane.py), [agent_plane/](agent_plane/)                                 |
| A measurement  | the top camera's colours and depth turned into "where is each part, which steps hold", to stand in for the simulator's own description                           | [robot/plane_sight.py](robot/plane_sight.py)                                              |
| Tests          | the policy alone, a fixed script, the agent; each of the agent's decisions held against the true scene; the model's eyes and the measurement on recorded moments | [eval/](eval/)                                                                            |

## Results

Twenty layouts none of it had seen, the small policy `small_v5`, unless a row says otherwise.

| Who supervises the policy, and what it is told about the scene                                          | Airplanes assembled     | Said "done" wrongly | Median time |
| ------------------------------------------------------------------------------------------------------- | ----------------------- | ------------------- | ----------- |
| nobody                                                                                                  | 4 of 20                 |                     |             |
| a fixed script that reads the simulator                                                                 | 20 of 20                |                     |             |
| **the agent, told the scene by the simulator**                                                    | **20 of 20**      | 0                   | 617 s       |
| the agent with pictures only (six layouts)                                                              | 6 of 6                  | 0                   | 1231 s      |
| the agent with the depth camera's measurement                                                           | 17 of 20                | 0                   | 983 s       |
| **the agent with the measurement and the drill's own report, on 20 layouts nothing was tried on** | **18 of 20**      | 0                   | 560 s       |
| a fixed script with the same measurement and report, on those same 20 layouts (four rounds)             | 19, 18, 20 and 19 of 20 | 0                   |             |

Other numbers that matter:

- **The policy.** Its first try at a step reaches the goal 82 percent of the time; two more takeover rounds made
  that 90 and 91 percent (`small_v6`, `small_v7`), and the newest assembles 13 of 20 airplanes alone.
- **GR00T N1.7** after 2.1 million samples (16 percent of NVIDIA's own fine-tuning budget for LIBERO): first try
  reaches the goal in 28 of 69 steps, mostly the drill's steps. With the fixed script behind it 7 of 10
  airplanes, 9 of 10 with a guard that pauses it when it shoves things about. With the agent: 2 of 3.
  A second night of the same training (to 2.6 million samples) made it worse: 5 of 31 steps on four layouts
  against 13 of 30 before. The first night's checkpoint stays the one in use. Four more agent runs over it with
  the guard on all broke off after about half an hour, when the conversation outgrew Qwen's context: one with
  the airplane assembled and only the drill to put back, three unfinished. The guard had kept the screw rack in
  place (2.4 cm against 34 the day before).
- **Qwen's eyes.** Shown pictures of a part the policy had let go in the wrong place, it said "not done" 2 times
  in 21. Its answer follows the wording of the question more than the picture.
- **The measurement** is right on all 634 recorded moments, after two corrections made on those same moments. The
  agent runs then showed two flaws its own test had not (a body lying 20 mm along its tray taken for seated; a
  wing lying across the tray's rim making a screwed-down body look unseated). Both are fixed.
- **The agent's decisions** to go on to the next step or to try a step again, held against the true scene. Told
  by the simulator: 176 of 176 right. With the measurement: 130 of 132, then 161 of 162 in the last batch; every
  wrong one came from a wrong measurement. It never called an unfinished airplane done.

## What it shows

1. The loop of the demo works end to end with a local model: watch, stop, repair, hand back, verify, and a
   pull on the wing before saying "done".
2. A fixed script does as well as the agent, both when the simulator tells it the scene (20 of 20) and when it
   goes by the measurement (18 to 20 of 20). Once every step can be checked reliably, "try the policy, check,
   else call the program" needs no language model. What the agent adds is that the same supervision works from
   a page of instructions, that it leaves more steps to the policy, and that it says in words what failed.
3. Verification is the weak link, and a vision-language model looking at pictures is not the answer to it.
   A plain measurement from a depth camera is: with it the agent decides as well as when the simulator tells it.
4. Nearly every airplane lost with the measurement was lost by the repair programs or by the policy shoving
   things about, not by the agent's judgement.

## What still fails

- The policy pushing the screw rack or the whole airplane 10 to 20 cm across the table. Three of the four
  layouts lost in the last two agent batches went that way. The guard against it reads the simulator. A guard
  from what the hand feels was built that night: it notices the hand shoving the heavy rack, and does not
  notice a held part shoving the light airplane.
- The repairs. A top wing dropped in front of the nose with its knob out of reach, a body on its side, a screw
  lying with its head on another part: each lost layouts on Dec 25. Programs for all three were written that
  night and pass on staged scenes (the wing 5 times in 8, the body 6 in 8, the screw 8 in 8). In the script's
  rounds they did not change the count (19 of 20 before, 19 of 20 with all of them); a wing lying askew on top
  of the body is still not taken. No agent run has used them yet.
- The policy's first step fails more often after the arm has swung aside for a measurement (about 4 in 10
  against 1 in 4). Cause not found.
- GR00T seldom places a part (body 1 of 10, wing 0 of 9), and more training on the same demonstrations did not
  help. It has never been given demonstrations of its own failures, which is what lifted the small policy.
- Long runs break the harness: after 60 to 75 tool calls the conversation no longer fits Qwen's 65536 tokens and
  the run ends on an error. A weak policy makes long runs. Most of the text was the model's own earlier
  thinking. The proxy now leaves that out, and shortens older tool answers. In one live run of 60 calls the
  conversation then stood at 30946 tokens where it had stood at 49666, and grew half as fast. That pushes the
  limit out to about 150 calls (extrapolated, not run); it does not remove it.

## Things to know

- The measurement needs a toy: flat colours, known drawings, one camera straight above, exact depth. With
  depth noise it needs the usual smoothing first (then at most 7 of 634 moments wrong up to 8 mm of noise).
- The agent runs with the measurement were restarted several times as they showed flaws in my own code. Each
  restart is described in PLANE.md and the earlier runs are kept (`runs/sight-v1`, `runs/sight-v2`, `runs/sight2-*`).
- The small policy is a model I added; you asked for GR00T. GR00T alone was too weak after the first day.
- README.md shows as modified in git: an editor reformatted its tables. That change is not mine and is neither
  committed nor reverted.
- Films: [runs/film_plane_4x.mp4](runs/film_plane_4x.mp4) (the agent told by the simulator),
  [runs/film_plane2_4x.mp4](runs/film_plane2_4x.mp4) (with the measurement, over GR00T, with pictures only).
  `runs/`, `data/` and `checkpoints/` are not in git.
