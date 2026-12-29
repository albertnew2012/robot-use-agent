# Toy airplane assembly in Isaac Sim

A study of the agent demo on NVIDIA's GR00T 2 page (`agentic_assembly_plane.mp4`), in which an agent watches a
learned policy assemble a toy airplane, stops it when it goes wrong, repairs the scene with programs and hands
back. This is a much smaller version of that demo, built to see the same loop work end to end on one desktop with
two 24 GB cards: Isaac Sim, a learned policy, programs, and Qwen 3.8 as the agent.

One page of what was built and what came out: [SUMMARY.md](SUMMARY.md). This file has the detail, in this order:
the results with the simulator telling the agent the scene; the same without it (pictures, a depth camera's
measurement, a fixed script for comparison); the pipeline, the task, the programs, the two policies; how to run it.

## Results

Twenty layouts that neither the policy nor the agent had met before (seeds 5100 to 5119), the same twenty in every
row, the same policy (`small_v5`) in every row:

| Who supervises the policy | Assembled | Steps that hold, of 8 | Steps done by the policy | Steps done by a program | Said "done" wrongly | Median time per layout |
|---|---|---|---|---|---|---|
| nobody: one try per step, on to the next step only when the goal holds | 4 of 20 | 3.2 | all | none | | 127 s simulated |
| nobody: up to three tries per step, nothing set right in between | 4 of 20 | 3.5 | all | none | | 180 s simulated |
| a fixed script: one try per step; if the goal does not hold, tidy up and call the program | 20 of 20 | 8.0 | 131 of 160 | 29 of 160 | | 233 s simulated |
| **the agent** (Qwen 3.8): watches, stops, repairs, hands back | **20 of 20** | 8.0 | 149 of 160 | 11 of 160 | 0 of 20 | 617 s on the clock (276 s simulated) |

For comparison, NVIDIA's page gives 98 of 100 with the agent and 71 to 84 for the policy alone, on a real robot
and a much harder version of the task.

What the table says:

- **The policy alone seldom gets through eight steps.** Its first try at a step, from a scene that is in order,
  reaches the goal 131 times in 160 (82 percent). Eight such steps in a row come to about one airplane in five,
  which is what was measured.
- **Trying again blindly does not help.** A failed try usually leaves something the policy seldom met in training: a part
  let go beside its seat, a screw lying on the table, the drill fallen over. More tries from there reach a third
  of a step more on average and no more airplanes.
- **With the agent, all twenty were assembled, and the policy still did 149 of the 160 steps.** The agent stopped
  the policy 47 times. It then set the scene right (`cap_put_back` 10 times, `cap_clear` 4, `cap_take_off_wing` 4,
  `cap_stand_drill` 2, `cap_put_down` 2), sometimes brought the hand over the part the step begins with
  (`approach_object`, 25 times) and started the policy again: 196 policy starts for 160 steps. When a step failed twice it gave that step to a program (`cap_do_step`,
  11 steps). Before saying "done" it pulled on the wing in every run (`cap_tug_wing`) and saw the whole airplane
  come up. It never said "done" for an airplane that was not assembled.
- **A fixed script gets the same count.** This is the honest limit of the result. Whether a step's goal holds is
  read from the simulator in both rows, and with that knowledge "try the policy, else call the program" needs no
  language model. What the agent row shows is that the same supervision works when it is not written as code: the
  agent was given the eight sentences, the tools and a page of advice
  ([agent_plane/AGENTS.md](agent_plane/AGENTS.md), [the recover skill](agent_plane/.claude/skills/recover/SKILL.md)),
  and decided each stop and each repair itself from the pictures and the scene description. It also leaves more
  of the work to the policy than the script does, because it repairs and lets the policy try again.
- **It is slow.** About ten minutes per airplane for under five minutes of the robot moving. Qwen takes 10 to 15
  seconds per look, during which the policy keeps going; that is why the server stops the policy by itself when
  the goal of its step holds (lesson from a trial run that ran out of time).

Step by step, on the same twenty layouts:

| Step | Policy's first try, scene in order (script row) | Policy alone: layouts that got past this step | With the agent: by the policy | With the agent: by a program | With the agent: policy starts |
|---|---|---|---|---|---|
| 1 body on the wheel base | 14 of 20 | 13 | 18 | 2 | 23 |
| 2 screw in the tail hole | 16 of 20 | 13 | 18 | 2 | 27 |
| 3 tighten the tail screw | 16 of 20 | 11 | 19 | 1 | 25 |
| 4 drill back | 20 of 20 | 11 | 20 | 0 | 20 |
| 5 top wing on the body | 9 of 20 | 4 | 19 | 1 | 30 |
| 6 screw in the wing hole | 17 of 20 | 4 | 17 | 3 | 28 |
| 7 tighten the wing screw | 19 of 20 | 4 | 18 | 2 | 23 |
| 8 drill back | 20 of 20 | 4 | 20 | 0 | 20 |

### What still fails, and why

The policy. How its 29 failed first tries ended (`eval/plane_failures.py`, from the traces of the script row):

| How the try ended | Count | Steps | Likely cause |
|---|---|---|---|
| the part was let go in the wrong place | 15 | all but the drill's way back | 1 to 2 cm off at the seat or hole, more than the capture rules forgive; the held part hides the target from the wrist camera |
| still holding the part when the time ran out | 7 | body, tail screw, tightening, wing | not found. In six the hand was still moving about above the airplane; in one it held the body 8 mm above its seat for 44 seconds without letting go |
| took the drill when told to place the wing | 4 | wing | the wing step begins where the drill was just put back, with the open hand above the drill, which looks like the beginning of a tightening step; the picture wins over the sentence |
| never closed on the part | 2 | wing | not found; the wing is taken by a knob of 20 by 18 mm, the smallest thing to take after the screws |
| reached the goal and took the part out again | 1 | body | the policy does not know it is done; with the agent, the server stops it there |

The wing is the weak step (9 of 20). Under the agent it is also the step with the most restarts: 30 starts for 20
wings, 19 of them placed by the policy in the end. A start under the agent is not much likelier to work than a
start in the script row (about 6 in 10 against 9 in 20); what makes the difference is that the scene is set
right after each failure and the policy gets another start.

The agent. It lost no layout here, but:

- It depends on the simulator's description of the scene (`where` in `watch` and `check_assembly`) to know that a
  step's goal holds. It looks at the pictures and often says what it sees in them, but nothing in these runs
  shows that it could do without the description. A real robot would need a perception step in its place.
  The next section takes the description away: with pictures only, and with a depth camera's measurement.
- Its repairs are programs that read exact positions. Three cases are beyond them and would end a run: a body
  lying on its side, an airplane pushed out of the arm's reach, a wing whose knob is jammed against the body.
  None happened in these twenty layouts. In the runs without the description they did: the layouts lost there
  were lost to a body on its side, to the screw rack pushed out of reach, to a screw that `cap_clear` could
  not take, and one to a wrong measurement.
- It follows the advice it was given ("after two failures at one step, use the program"). When it did something
  of its own, it was small: opening the gripper to let a held wing settle (layout 5117; the wing landed askew and
  it then took it off and started the step again).
- All agent runs before 15:22 on Dec 24 (the LIBERO runs in [LIBERO.md](LIBERO.md) and the trial runs on the airplane) had a
  stray line in the agent's instructions: Claude Code, used as the harness, had added a note from its own memory
  of this repo ("10 min cap, one run first, do not make Albert wait"). The launcher now switches that off
  (`CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`), and the twenty runs above were made without it.

Per-run logs, scores and videos: `runs/agent-5100` to `runs/agent-5119` (`.txt`, `.jsonl`, `.mp4`); the rows
without an agent: `runs/alone.jsonl`, `runs/alone-retry2.jsonl`, `runs/skills.jsonl`.
`python3 eval/plane_agent.py "runs/agent-51*.txt"` lists what the agent did in each run.

## Without the simulator's description

In the twenty runs above every answer of `watch` told the agent where each part was and which steps held, read
from the simulator. A real robot has no such thing. So: can the agent's model tell from the pictures, and what
can stand in for the description if it cannot?

### Can Qwen tell from pictures that a step is done? No

`eval/plane_probe.py`. The policy (`small_v5`) works step by step on 40 further layouts (seeds 5200 to 5239), on a
server that hides the scene from the agent (`--no-oracle`) and pauses the policy when the gripper lets go of what
it held. Then the arm goes to its starting posture for a picture from the front and one from above, and the
wrist camera is brought straight over the place of the step for a close-up. Each of these moments is saved with
the truth from the judge's side (640 moments). Qwen 3.8 is shown the pictures of one moment with the step's
sentence and goal and asked whether the goal holds (388 questions: every moment after a try, a quarter of the
moments before one).

| Moment | Cases | Right, without thinking | Right, with a little thinking |
|---|---|---|---|
| before the try: the goal does not hold yet | 68 | 41 | 56 |
| the gripper has let go, the goal holds | 198 | 192 | 123 |
| the gripper has let go, the goal does **not** hold | 21 | **2** | **9** |
| the time ran out with the part still held | 21 | 12 | 16 |
| tightening over, the screw is driven down | 68 | 56 | 10 |
| tightening over, the screw is not driven down | 12 | 2 | 11 |

- **Without thinking it says "holds" 321 times in 388.** Its one-sentence description of what it sees repeats the
  goal ("a grey screw is standing upright in the tail hole") also when the screw lies on its side on the body.
  Of the 21 parts that the policy let go in the wrong place it caught 2. Those 21 are the cases a supervisor is
  there for. I looked at three of them (a body tilted on the wheel base, a screw lying on the body, a wing
  askew): each is plain to a person in the picture from the front.
- **With a little thinking (7 seconds an answer instead of 2) it turns cautious, not accurate.** It catches 9 of
  the 21, and now rejects 75 of 198 parts that sit right, among them nearly every screw (9 of 69 accepted).
- **A driven screw sits 10 mm lower than one that was only put in, and it cannot see that** either way:
  56 and 2 without thinking, 10 and 11 with.
- **The close-up changes little.** Without it: 169 of 198 and 6 of 21.
- **The answer follows the wording more than the picture.** A first version of this test took its pictures at
  the instant the goal first held, with the hand still over the part, and worded the goals differently ("the
  body lies down in the tray", "... and the gripper has let go of it"). There Qwen accepted 56 of 126 steps that
  were done and rejected 21 of 32 that were not. The same pictures with the goals worded as above: 124 of 126
  and 4 of 32.
- A flaw that remains in the test: in the starting posture the arm stands over the middle of the table, so the
  picture from above shows the arm more than the airplane. The pictures from the front and from the wrist are
  clear.

Answers: `runs/probe-paused.jsonl` (no thinking), `runs/probe-paused-think.jsonl`, `runs/probe-paused-far.jsonl`
(no close-up), `runs/probe-v1.jsonl` and `runs/probe-v1-reworded.jsonl` (first version). Pictures:
`data/plane_probe2`, `data/plane_probe`.

### The agent with pictures only

The agent of the results table on a server that tells it nothing about the scene (`--no-oracle`), with only its
own eyes to check a step: pictures, the hand's position, the gripper's width, the alerts, and `look_at`, which
moves the arm out of the way and brings the wrist camera over a place. The policy is paused when the gripper
lets go (LET GO). Guide: [agent_plane_pictures/AGENTS.md](agent_plane_pictures/AGENTS.md). Six of the twenty
layouts (5100 to 5105), `small_v5`, 25 minutes each; the batch was cut short to give the time to the runs below.

| | Told by the simulator (same six layouts) | Pictures only |
|---|---|---|
| Assembled | 6 of 6 | 6 of 6 |
| ... and declared so after the pull check | 6 | 4 |
| ... assembled, but out of time first | 0 | 2 |
| Said "done" wrongly | 0 | 0 |
| Went on to a later step, and how often every step before really held | 42, always | 31, always |
| Tried a step again, and how often it really had not held | 7, always | 6, 3 times |
| Median time on the clock | 577 s | 1231 s |

- **It got all six, and that is weaker evidence than it looks.** On these six layouts the policy never let a
  part go in a wrong place, which is the case Qwen missed 19 times in 21 in the picture test. The three
  failures it caught were failures of motion, plain from the arm's course: twice the arm stalled (an alert),
  once it took the drill and put it straight back without going to the screw.
- **What it cannot see costs time.** All three steps it repeated without need were tightenings: it could not
  tell that the screw was down, so it had the policy tighten again. With `look_at` after every step it took
  twice as long as the agent that is told.
- So this row says that Qwen can keep a mostly working policy on its way from pictures and numbers. It does not
  say that Qwen can verify the assembly from pictures; the picture test above says it cannot.

### A depth camera in place of the description

NVIDIA's diagram has a third kind of thing beside the policy and the programs: providers of perception. Here
that is one measurement, [robot/plane_sight.py](robot/plane_sight.py): about 300 lines of numpy that turn the picture and the depth
of the camera above the table into the same kind of description the simulator gave ("body: in the tray of the
wheel base", "screw: in the tail hole, not tightened: its head stands 10 mm high", which steps hold).

| | |
|---|---|
| What it is given | the camera's colours and depth, its lens and pose, and the parts' drawings (`robot/plane_parts.py`: sizes, heights, where the holes are). No state of the simulator |
| How | every pixel becomes a point above the table; points are sorted by colour (blue body, red wheel base and wing, teal drill, wood rack and stand, pale screws and white trim); each part's flat top is fitted with a plane; the white fin says which end of the body is the tail, the knob which way round the wing lies |
| When a step holds | by the simulator's own conditions, each part against the one below it: the body's top 45 mm above the wheel base's deck and level with it, the wing's top 12 mm above the body's, a screw's head 20 mm above the part it goes through (put in) or 10 mm (tightened), the drill's top at 135 mm over its stand |
| What it costs | the arm goes to its starting posture and swings aside, out of the camera's view, and back: about 10 seconds a look |
| What it does not see | what the gripper holds (it goes along with the arm), and what lies under another part |
| One thing it borrows | the four screws are alike, so each measured screw is given the simulator's name for the screw at that place, as a handle for the programs |

The same test as for Qwen: 40 layouts, the policy step by step, a look before each try and after it, the judge's
truth beside it (`eval/plane_probe.py sight`; the camera's data of all 634 moments is kept, so the measurement can
be run again without the simulator: `eval/plane_sight_check.py`).

| Moment | Qwen from pictures, without thinking | Qwen, a little thinking | The measurement |
|---|---|---|---|
| before the try | 41 of 68 | 56 of 68 | 317 of 317 |
| the gripper has let go, the goal holds | 192 of 198 | 123 of 198 | 180 of 180 |
| the gripper has let go, the goal does **not** hold | 2 of 21 | 9 of 21 | **29 of 29** |
| the time ran out with the part still held | 12 of 21 | 16 of 21 | 29 of 29 |
| tightening over, the screw is driven down | 56 of 68 | 10 of 68 | 71 of 71 |
| tightening over, the screw is not driven down | 2 of 12 | 11 of 12 | 8 of 8 |

(The policy was run again for the measurement, so the two tests have the same layouts and kinds of moment but
not the same moments.)

How much of that is earned:

- **It was corrected on these very moments.** The first version judged heights above the table and was run live
  during the test: 628 of 634, with all six misses on one layout (5208), where the body sat in its tray 2.5
  degrees off level and the simulator's own check passes that. Judging each part against the one below it, with
  that tolerance, gives 634 of 634; a mistake made on the way (taking the tray's rim for the deck when the wing
  hides the deck) was also found on these recordings. The agent runs below are the test it was not tuned on.
- **The simulator's depth has no noise.** With noise added to every pixel of the depth picture, the count of wrong
  answers among 610 of the moments goes 3 (1 mm), 16 (2 mm), 94 (4 mm), 237 (8 mm). They are steps that hold
  reported as not holding: the parts let go in the wrong place and the screws not driven down stay right at
  every level (29 of 29, 8 of 8). So noise makes the agent do steps again, not skip them. With a median
  filter of 5 by 5 pixels run over the depth picture first, as one would with a real depth camera, the wrong
  answers among all 634 moments are 7 without noise (the filter rounds off the screws' heads), 7 at 2 mm,
  none at 4 mm and 2 at 8 mm. The filter is an option (`measure(view, smooth=5)`) and was off in the agent runs.
- **It needs a toy.** Flat colours, known drawings, one camera straight above, nothing in the way. It is a
  stand-in for the kind of perception a real cell would have, sized to this scene.

### The agent with the measurement in place of the description

The same agent, policy (`small_v5`) and twenty layouts as in the results table, on a server that tells it
nothing about the scene (`--no-oracle`). What it has instead: `check_assembly` is the measurement above; the
policy is paused when the gripper lets go of what it held (LET GO), since nobody announces that a goal holds;
the drill does not report; the pull check says how many grams came up. Its guide is
[agent_plane_sight/AGENTS.md](agent_plane_sight/AGENTS.md). 25 minutes for each layout, as before.

| | Told by the simulator | Told by the depth camera |
|---|---|---|
| Assembled | 20 of 20 | 17 of 20 |
| ... and declared so by the agent after its pull check | 20 | 12 |
| ... assembled, but the 25 minutes ran out before the last step or the check | 0 | 5 |
| Said "done" wrongly | 0 | 0 |
| Steps that hold at the end, of 160 | 160 | 139 |
| Steps the agent gave to a program | 11 | 23 |
| Went on to a later step, and how often every step before really held | 140, always | 96, 94 times |
| Tried a step again, and how often it really had not held | 36, always | 36, always |
| Median time on the clock | 617 s | 983 s |

- **The agent's judgement was as good as its instrument.** Whenever it tried a step again, the step really had
  failed; it never redid a step that was done (the pictures-only agent did, below). Both times it went on
  wrongly it had been told wrongly: on layout 5113 the measurement called a body seated that lay 20 mm along the
  tray with its nose up on the rim. That came from a tolerance I had widened for one layout of the measurement's
  own test. It is corrected (the body must also be over the tray's middle, checked live on bodies put 21 mm off)
  and not in these numbers.
- **Three layouts were lost, none of them by a wrong "done".** 5113 as above (the run then broke off on an error
  of the model server). On 5110 and 5114 it was the repair programs: a screw that the policy had dropped lay
  with its head on the wheel base or on the body, `cap_clear` could not take it, and on 5110 its try shoved the
  wheel base 5 cm and tipped the body, which a later program then laid on its side. The programs cannot right
  a body that lies on its side.
- **Five more ran out of time one step short, all at the same place:** the drill was not back in its stand.
  Without a report from the drill the policy has to bring the drill back unasked after tightening, under the
  sentence "tighten ...", and it often drops it instead. With the simulator's description the server stops the
  policy the moment the screw is down, and "put the drill back" is then a step of its own, which the policy
  did 20 times in 20.
- **The first step fails more often here**, and each failure leads into the repairs: the body was not seated
  after the policy's first try on 7 of the 20 layouts, against 3 of 20 with the simulator's description. The
  one difference at the start is that the arm has swung aside for a measurement and come back. Over all my tests the first step fails about 4 times in 10 after such a swing and about 1 time in 4
  from the reset posture, though not on every layout, and bringing the arm back to within a tenth of a
  millimetre did not clearly change it. I have not found the cause. A policy that has seen every demonstration
  of this step begin from exactly one posture may simply be touchy about it.
- **This was the third start of this batch.** The first was stopped after one layout (a screw under the body,
  which led to the fixes of `cap_clear` and of the body program), the second after four (to make the arm's
  return exact, which turned out not to matter). Their runs are kept in `runs/sight-v1` and `runs/sight-v2`.

### With the drill's own report, on layouts nothing had been tried on

The measured agent once more, with what the first batch had taught. The drill reports a screw it has driven down
(`--drill-signal`), as a power screwdriver would, so the policy is paused there with the drill in its hand and
"put the drill back" is a step of its own again. The measurement has its check that the body lies over the
tray's middle, the pull check reads on the way up, and the guide says never to let a held part fall. And it ran
on layouts that neither I nor any of the code had seen.

| | No report from the drill, layouts 5100 to 5119 (above) | With the report, 5120 to 5127 (stopped after eight) | With the report, 5140 to 5159 |
|---|---|---|---|
| Assembled | 17 of 20 | 6 of 8 | **18 of 20** |
| ... and declared so after the pull check | 12 | 6 | 18 |
| ... assembled, but out of time first | 5 | 0 | 0 |
| Said "done" wrongly | 0 | 0 | 0 |
| Went on to a later step, and how often every step before really held | 96, 94 times | 46, 43 times | 133, always |
| Tried a step again, and how often it really had not held | 36, always | 10, always | 29, 28 times |
| Steps the agent gave to a program | 23 | 11 | 18 |
| Median time on the clock | 983 s | 757 s | 560 s |

- **With the drill's report the agent is as quick with a depth camera as with the simulator's description** (560 s
  against 617 s), and no run ended with the airplane assembled and the clock run out. It needs fewer looks:
  tightening and the drill's way back are checked by one measurement.
- **Its decisions were right 161 times in 162 in the last batch.** The one step it redid without need was a body
  it had been told was "75 mm off the tray's middle": a top wing lay across the rim and hid half of it. A
  tightened tail screw now settles that the body is in its tray. That is the second flaw of the measurement
  that only agent runs brought out (the first was the body lying along its tray, layout 5113); its own test of
  634 moments showed neither.
- **The four layouts lost in the two batches were lost to the policy pushing things, and to what the programs
  cannot do afterwards.** 5127: it shoved the screw rack 22 cm toward the robot, out of the programs' reach and
  out of the part of the table the camera looks at. 5148 and 5157: at the wing step it shoved the whole
  airplane 13 and 16 cm, and the wing ended leaning against it with its knob where nothing can take it; on
  5148 the agent said so and stopped, on 5157 the time ran out. 5120: the agent itself opened the gripper with
  the body 29 cm up, and the body ended on its side (the guide now forbids that, and a program rights such a body).
- **The guard against shoving is not here.** It reads the simulator, and this agent is not given the simulator.
  With the description the small policy never moved the wheel base more than 3.4 cm in a run; in these
  batches it moved it more than 4.5 cm in 15 of 48 runs. Why it pushes more here is open; the first step
  failing more often after a measurement (above) is part of it.
- The first of the two batches was stopped after eight layouts to make two changes (the guide's line about
  letting parts fall, and a program's report of a body on its side) and started again on other layouts, so that
  the last column is one setup from beginning to end.

### A fixed script with the same senses

What does the language model add once every step can be checked by measurement? The same question as in the
results table, asked again without the simulator. `eval/plane_eval.py --mode measured` is the plainest
supervisor that the same senses allow: the policy gets one try at a step and is paused by the gripper letting
go or by the drill's report; the measurement says whether the step holds; if not, the step's program is
called once and the step is measured again; at the end the wing is pulled. It never reads the simulator and
does nothing else: no stopping early, no repair of its own, no second try. The same twenty layouts as the
agent's last batch (5140 to 5159), `small_v5`.

| Supervisor | Programs | Assembled | Said "done", and wrongly | Steps the policy did at its first try |
|---|---|---|---|---|
| **the agent** (last column of the table above) | as on Dec 25 | 18 of 20 | 18, 0 | |
| the script | the same | 19 of 20 | 19, 0 | 129 of 157 |
| the script | with `clear` and `right_body` hardened | 18 of 20 | 17, 0 | 130 of 155 |
| the script | the same, a first wing program, and the force guard (below) | 20 of 20 | 18, 0 | 118 of 160 |
| the script | all four hardened programs as they stand, and the force guard | 19 of 20 | 19, 0 | 132 of 157 |

- **The script does as well as the agent.** Eighteen to twenty of twenty, with the differences inside what the
  policy's luck gives from one run to the next: the agent lost layouts 5148 and 5157, the four script rounds
  lost 5153, then 5146 and 5148, then none, then 5145. So this is the result of the first table over again:
  when each step can be checked reliably, by the simulator or by a measurement, "try the policy, check, else
  call the program" needs no language model.
- **The hardened programs did not show in the count either**: 19 before them, 19 with all of them. Their cases
  are rare (a screw in the tray, a body on its side), and the one that is not rare, the top wing, is only half
  mended: the layout lost in the last round had the wing lying askew on top of the body, which the wing
  program still does not take.
- **Why the script is not worse off for being simple.** It gives a failed step to the program at once. The agent
  gives the policy a second try first, as its guide tells it, which leaves more steps to the policy (6.8 of 8
  against 5.9 to 6.5) and gives the policy twice the chance to push things about while failing.
- **What the agent does that the script cannot** showed in these runs but not in the count: it stopped the
  policy 33 times before a try had run its course, it took a wing off and cleared screws on its own judgement,
  and when a layout was beyond repair it said which step had failed and why, where the script stops without a
  word. Whether that is worth ten seconds of thinking per look is a fair question; on this task, with these
  programs, the numbers say no.
- The script takes about 275 seconds of simulated time for an airplane, the agent about 300; on the clock the
  agent's 560 seconds are mostly Qwen.

Runs: `runs/script-sight.jsonl`, `runs/script-sight-new.jsonl`, `runs/script-sight-feel.jsonl`,
`runs/script-sight-final.jsonl`.

### A guard from what the hand feels: half an answer

The policy shoving things across the table lost three of the last four layouts, and the guard against it reads
the simulator. An arm with torque sensors in its joints feels what it pushes against, so the simulator's
version of that was tried: a contact sensor on the hand and its two fingers (`PLANE_FEEL=1`), and a rule in
the server (`--force-guard 2`).

- **Force alone does not tell shoving from work.** Setting the drill into its stand presses sideways with up to
  7 N; shoving the 1.5 kg screw rack with 3 to 5 N.
- **Travel under force does, for the rack.** The rule pauses the policy when the hand goes 3 cm sideways, low
  over the table, with more than 2 N on it all the way. In 290 ordinary tries of the policy the most was
  1.2 cm and the rule never fired; the rack pushed on purpose gave 6 cm.
- **It does not feel the airplane being shoved.** In the two script rounds with the guard on the policy
  pushed the wheel base 5 and 6 cm, twice, both times with the body it was holding. The hand felt 1 N at
  most and not steadily: a wheel base of 250 g slides too easily, and what a held part passes on to the
  fingers is mostly friction, which this sensor does not count. The guard never fired.

So it covers the bare hand against something heavy and not a held part against something light, which is the
commoner case. It is in the code, off unless asked for, and makes no claim beyond that.

## What is the same and what is not

| | NVIDIA's demo | Here |
|---|---|---|
| Robot | two YAM arms, real | one Franka arm, Isaac Sim 5.1 / Isaac Lab 2.3.2 |
| Toy | Battat airplane: body, two wings, two screws, a toy drill | the same parts built from boxes: wheel base, body, top wing, four screws, a drill |
| Handling | parts are turned over, held by one arm and worked on by the other | everything from above; nothing is turned over |
| Start | parts dumped on the table | parts laid out at random places and turns; screws stand in a rack, the drill in a stand |
| Policy | GR00T 2, post-trained on teleoperation | a small policy trained from scratch on scripted demonstrations; GR00T N1.7 was fine-tuned too and reaches four steps in ten (below) |
| Agent | a reasoning model with tools | Qwen 3.8 through Ollama, with Claude Code as the harness |
| Agent's tools | policy (start, stop, mode), cameras, CaP programs | the same three kinds |
| How the agent knows a step is done | not said on the page; the pipeline has perception providers | three ways tried: told by the simulator (20 of 20), its own eyes (not reliable), a measurement from a depth camera (18 of 20 on new layouts) |
| What the agent is worth | 98 of 100 against 71 to 84 for the policy alone | 20 of 20 against 4 for the policy alone; but a fixed script with the same checks does as well |
| Fits | real chamfers, a real thread, a real socket | rules of the simulator (next section) |

## The pipeline

```
┌─────────────────────────────────────────────────────────┐
│ Agent: Qwen 3.8 (Ollama)                                │  observe → reason → act → verify
│ run by Claude Code as the harness                       │  agent_plane*/AGENTS.md, recover skill
└────────────────────────────┬────────────────────────────┘
                             │ MCP, 17 or 18 tools (mcp_plane.py)
┌────────────────────────────▼────────────────────────────┐
│ Robot server (HTTP, port 8900)                          │  robot/robot_server.py
│ one thread steps the simulator                          │  events: DROPPED, MISSED, stalled, LET GO, goal holds
└────────┬───────────────────┬───────────────────┬────────┘
         │ wam_act           │ cap_*             │ check_assembly
┌────────▼────────┐ ┌────────▼────────┐ ┌────────▼────────┐
│ Policy          │ │ Programs        │ │ Measurement     │  robot/plane_policy.py, robot/plane_programs.py,
│ pictures → hand │ │ poses → hand    │ │ depth → scene   │  robot/plane_sight.py
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘
         └───────────────────┼───────────────────┘
┌────────────────────────────▼────────────────────────────┐
│ Isaac Sim: Franka, table, parts, the rules of the toy,  │  robot/plane_world.py
│ cameras (front, wrist, above with depth)                │  robot/plane_parts.py
└─────────────────────────────────────────────────────────┘
```

The agent never moves a joint. It starts the policy with one sentence (`wam_act`), watches pictures and a short
description of the assembly (`watch`), stops the policy (`stop_wam`), and calls programs (`cap_put_back`,
`cap_stand_drill`, `cap_do_step`, ...) to set right what the policy got wrong.

Where the description of the assembly comes from is the one thing that differs between the three ways the agent
was run:

| Agent folder | The agent is told where the parts are and which steps hold ... | Server |
|---|---|---|
| [agent_plane](agent_plane) | by the simulator, in every answer of `watch` (the twenty runs of the results table) | default |
| [agent_plane_pictures](agent_plane_pictures) | not at all: pictures, the gripper, the alerts, and a close look with `look_at` | `--no-oracle` |
| [agent_plane_sight](agent_plane_sight) | by a measurement from the depth camera above the table, when it asks (`check_assembly`) | `--no-oracle` |

## The assembly

Eight steps. Each has one sentence that the policy was trained on:

| Step | Sentence | Goal |
|---|---|---|
| 1 | put the airplane body on the wheel base | the body lies in the tray of the wheel base |
| 2 | put a screw in the tail hole | a screw stands in the tail hole, its head 10 mm high |
| 3 | tighten the tail screw with the drill | that screw is down and holds (the drill is still in the hand) |
| 4 | put the drill back in its stand | the drill stands in its stand |
| 5 | put the top wing on the airplane body | the wing lies between the two ridges, hole toward the nose |
| 6 | put a screw in the wing hole | a screw stands in the wing hole |
| 7 | tighten the wing screw with the drill | that screw is down and holds |
| 8 | put the drill back in its stand | the drill stands in its stand |

The airplane counts as assembled when both screws are tight and hold the wheel base and the top wing.

### What is a rule of this simulator and not physics

The parts are boxes with sharp edges, and the policy sees the table through two cameras of 256 pixels. Before
the last three rules below were added, the policy alone put the body on in 1 of 22 tries and tightened a screw in
1 of 44; they stand in for what a real toy has. All are in `robot/plane_world.py`.

| Rule | What it stands in for | Why it was needed |
|---|---|---|
| Tightening: the drill's bit on a screw's head for one second makes the screw sink by 10 mm | a thread | none in the simulator |
| Holding: the parts a tightened screw goes through are joined, as they lie at that moment | a tight screw | the same |
| A body or top wing let go within 20 mm and 12 degrees of its seat slides in (`SLIDE_IN`) | rounded edges | the tray forgives 4 mm; the policy let go 12 to 17 mm off |
| A screw let go standing within 12 mm of a free hole slides in (`SCREW_IN`) | countersunk holes | the held screw hides the hole from the wrist camera |
| The bit turns a screw from up to 20 mm off its head; the drill slides into its stand from 25 mm (`DRILL_ON`, `DRILL_IN`) | a wide socket, a cup | the bit is under the drill, where neither camera sees it |

The scripted programs do not need these rules: they read exact positions from the simulator and place to a
millimetre. That is also why they are not a fair model of a camera-driven robot, and why the agent's checks
(`check_assembly`) read the simulator's own state here, not pictures.

## The programs (the CaP side)

`robot/plane_programs.py`. A program talks to a "mover" that can move the hand, work the gripper and say where a
part is. The same programs serve three times:

- **as demonstrations**: run one after the other, recorded, they are what the policy learns from
  (`train/record_plane_demos.py`);
- **as repairs for the agent**: `put_back`, `put_down`, `clear`, `stand_drill` (a fallen drill is taken near its top,
  the hand tips over until the drill hangs bit down, and it goes into its stand from the side), `take_off_wing`,
  `tug_wing` (the final check: pull the wing up 2 cm and see whether the airplane comes along);
- **as takeover**: `finish(step)` does a step from wherever a policy left things. It has two halves:
  `make_ready` (put away what the hand holds wrongly, clear a screw that lies on the airplane, lay an askew part
  flat, stand the drill up) and `do_step` (the step in the ordinary way). `cap_do_step` is `finish`.

Taking and placing depend only on where the hand is, not on how it got there: right above the part it goes
down, near and higher it goes sideways, anywhere else it first rises to the travelling height. That matters for
learning (below).

Most of the airplanes the agent lost without the simulator's description were lost in a repair, so four
programs were hardened after those runs, each checked on scenes staged for it and not yet in any agent run:

| Program | What went wrong | What it does now | Staged check |
|---|---|---|---|
| `clear` (a screw lying where it is in the way) | with the screw's head on the wheel base the fingers closed on the base as well: in an agent run that shoved the wheel base 5 cm and tipped the body over, in the staged scene it dragged the airplane 13 cm | lets go when it has closed on more than a screw's width; backs off when the fingers land on something; then pushes the screw to open table with the closed fingers | a screw in the tray, with its head on the wheel base, on the wheel base, against the seated body, on two layouts: 8 of 8 cleared, the body stays seated, the wheel base moves 1.3 cm at most |
| the body step | put the body down on a screw that lay in the tray, and put a body that lay on its side into the tray rolled over, where it jams | clears a screw from the tray first; a body on its side is righted first | the screw in the tray: cleared and the body seated |
| `right_body` (new; part of the body step) | nothing could right a body that lay on its side | takes it by its two faces (45 mm), lifts it, turns it 50 degrees in the air and sets it down with its lower edge just above the table, where it falls onto its underside | a body on its side at four angles on two layouts: righted 6 times in 8 and then seated; the two misses leaned on another part, which it reports |

| the wing step and `take_off_wing` | the policy's commonest way to lose an airplane at the end: it drops the top wing in front of the nose, leaning on the wheel base, and "the knob of the top wing could not be taken where it lies" | a wing that leans, or whose knob cannot be taken, is taken by its two long edges with the hand tilted as the wing lies, or pushed off what it leans on, and laid flat on a free spot; then by the knob as usual | the wing set down on and in front of the nose on two layouts: seated 5 times in 8 (before: once); of the five that leaned as in the lost runs, 4. A wing lying level on top of the nose is still not taken |

Pushing the body over was tried first and only slid it. 50 degrees is past the 42 at which the body tips by
itself and as far as the hand can turn without its housing meeting the table.

## The policy

### GR00T N1.7, fine-tuned: four steps in ten after 2 million samples

GR00T N1.7 was fine-tuned first, from the LIBERO checkpoint in `~/Desktop/Isaac-GR00T` (the same arm, two
cameras and kind of action), with that repo's own code and `train/finetune_groot_24gb.py` as a thin wrapper.

| | |
|---|---|
| What trains | the action head, 1.62 billion weights; the backbone stays frozen |
| Memory | NVIDIA's defaults need about 32 GB. With the backbone loaded in bfloat16 and Adafactor in place of AdamW: 19 GB at batch 8, 22 GB at batch 24 |
| Speed on one RTX 3090 | 1.3 steps a second at batch 24: 31 samples a second, 2.7 million a day |
| NVIDIA's LIBERO fine-tune | 8 GPUs, 20000 steps of 640 samples: 12.8 million samples |
| Here, all runs together | about 2.6 million samples (20 percent of that); the best checkpoint is from 2.1 million |

What it did at each stage. The last two rows are first tries at a step from a scene that is in order, on the
final layouts (the script row's setting); the first two are steps completed on a few development layouts:

| After | Samples seen so far | Steps that reach the goal |
|---|---|---|
| the first runs | 0.1 million | 0 of 12 |
| 30000 steps on data with only the pauses taken out, no takeover episodes | 0.9 million | 1 of 24 |
| + 20000 steps on the data the small policy learns from (eight steps, takeover rounds 1 to 5) | 1.4 million | 5 of 37 |
| + 30000 more of the same (11 hours in all for the 50000) | 2.1 million | 28 of 69 |
| + 20000 more of the same, a second night (4.5 hours) | 2.6 million | 5 of 31 |

The last row by step, on layouts 5100 to 5109: body 1 of 10, screw in the tail hole 2 of 9, tighten it 5 of 9,
drill back 8 of 9, top wing 0 of 9, screw in the wing hole 1 of 9, tighten it 4 of 7, drill back 7 of 7. It
handles the drill and seldom places a part. With the fixed script behind it (try the policy, else tidy up and call the program) 7 of the 10 airplanes were
assembled. The three that were not show what a weak policy does to its supervisor: GR00T had pushed something
to where the programs cannot reach it, the body to the far edge of the table once (layout 5108), the screw rack
up against the robot's base twice (5101, 5109).

**With the agent over it** (the agent of the twenty runs, told the scene by the simulator; three layouts, 50
minutes allowed for each):

| Layout | Outcome | Time on the clock | Steps by GR00T | Steps by a program | Times the agent stopped GR00T |
|---|---|---|---|---|---|
| 5100 | assembled, "done" after the pull check | 1746 s | 4 (both tightenings, drill back twice) | 4 | 8 |
| 5101 | not assembled: 1 of 8 steps when the time ran out | 3000 s | 0 | 1 | 5 |
| 5102 | assembled, "done" after the pull check | 985 s | 5 | 3 | 7 |

This is the whole stack of NVIDIA's picture on this machine: Isaac Sim, a fine-tuned GR00T as the policy, programs,
and a language model deciding between them. All 26 of the agent's decisions to go on or to try a step again
were right (`eval/plane_verdicts.py`), and it never said "done" wrongly. The layout it lost it lost the same way
as the script: while it watched GR00T "circling the rack" for 37 seconds, GR00T dragged the screw rack 16 cm
toward the robot. The description the agent gets lists the screws, not the rack, so nothing told it; afterwards
the program could not reach the screws (four tries), and the agent's own attempt with the bare hand ended with
the rack lifted onto the airplane.

That is a job for the harness, not for the language model, which looks once in ten seconds. The server now
has a guard (`--guard`): a policy that moves the rack or the stand 3 cm, the wheel base 4.5 cm, or a body or
wing 5 cm without holding it, is paused with the alert PUSHED. The limits come from the recorded runs: under
the small policy the rack never moved more than 1.2 cm and the wheel base 3.4 cm in a whole run, under GR00T
23 cm and 7 cm.

With the guard on, the fixed script behind GR00T assembled 9 of the same 10 layouts (7 without). How much of
that is the guard's doing is less than it looks. It fired three times (a body and two top wings pushed 5 cm),
and one of those was on layout 5108, which had been lost to a body pushed out of reach. But the screw rack was
not dragged at all in this second run, so the two layouts lost to it before came through by the luck of the
draw. The one lost this time (5105): while trying to tighten the wing screw GR00T knocked the seated wing off
its seat, by a little less than the guard's 5 cm, and the screw came out; a script that does one step at a
time does not go back to redo an earlier one. GR00T's first tries in this run: 27 of 79.

**The agent over GR00T with the guard on** (the last morning, same checkpoint, layouts 5100 to 5103):
the guard did its part and the harness gave out. On 5101, the layout lost to the dragged rack, the guard paused
GR00T with the rack 2.4 cm from its place (34 cm the day before), and the agent had six of the eight steps
done, four of them by programs, when the run broke off. On 5100 it had four done, after GR00T's try at the
wing screw had knocked the drill out of its stand, the screw out of its hole and the wing off its seat, and
it was starting to repair that. On 5102 the airplane was assembled, both screws tight, with only the drill
still to go back, three steps by GR00T and four by programs. On 5103 it had five done, two by GR00T and three
by programs, and after four tries by GR00T at the wing screw was fetching a screw with its own commands.
In the four runs the agent went on to a later step 23 times and started a step again 20 times, each time
rightly, and it called none of them finished.

All four runs ended the same way, after 27 to 36 minutes and 62 to 76 tool calls, with the model server's
error "no user query found in messages". The model server's log has the conversation at 59897 to 63192 tokens
at the last answer of each run, of Qwen's 65536: the next request no longer fitted and its beginning was cut
away. The proxy already left out the older pictures. What filled the rest, counted on the fourth run: 95000
characters of the model's own earlier thinking, 63000 of tool answers (19000 of those the harness's notes on
where it had stored each picture) and 9000 of what the agent said. A first fix, which cut older tool answers
short, was in place for the fourth run and did not save it: it took out too little. The proxy now also leaves
out the thinking of all but the newest turns, and the picture notes (`agent_proxy.py`). That is tested by
replay only: the fourth run's conversation, as it stood when the run broke, was sent to Qwen again. With the
old trimming and a system prompt as long as the real one it gives the same error; with the new trimming it is
answered, at 37849 tokens. (The replay lacks the tool list, so the instruction files, repeated, stand in for
it. Without the repeats the old trimming comes to 60777 tokens and the new to 31349.)

One live run with the new proxy followed, on layout 5103 again, cut off after 21 minutes as planned: 60 calls,
no error, the same five of eight steps done. At its 60th answer the conversation stood at 30946 tokens, where
the run that broke stood at 49666, and it grew by 376 tokens an answer where that one grew by 681. So the
limit is pushed out, not removed: at that rate it would come after about 150 answers in place of 66. No run
that long has been made.

**More of the same training made it worse.** A second night of 20000 steps on the same data, begun from the
checkpoint above with the learning rate started over, brought the training loss down a little further (about
0.042 to 0.038) and the robot's first tries from 13 of 30 to 5 of 31 on the same four layouts (5100 to 5103; the
test was stopped there). Only "put the drill back" survived. Four layouts are few and the policy's luck swings,
but nothing in it says "better", so the checkpoint of the first night stays the one in use
(`checkpoints/plane_v3/checkpoint-50000`). What the small policy needed at this point was not more passes over
its demonstrations but demonstrations of its own failures (the takeover rounds); for GR00T those were never
recorded with GR00T itself at the controls.

The first night's curve rose steeply, at 16 percent of NVIDIA's own fine-tuning budget for LIBERO; the second
shows that the budget is not the whole story. `train/plane_to_lerobot.py`
writes the recordings as a GR00T dataset with the same filters as the small policy's trainer;
`checkpoints/plane_v3/checkpoint-50000` is the model of the 2.1 million row.

### The small policy

`robot/small_policy.py`, trained by `train/train_small.py`. Two pictures (front and wrist camera, 256 pixels),
the hand's state and the step's sentence go in; the next 24 actions come out, of which 8 are carried out before
it is asked again. It is the recipe of ACT (Zhao et al. 2023) without its variational part: a ResNet-18 per
camera (torchvision's ImageNet weights), a transformer encoder over the picture patches, a decoder with one query
per future action, an L1 loss. 25 million weights. It trains at about 7 steps a second with 64 samples each on
one card, and answers in 12 ms inside the simulator's own process. The sentence is not read as language: each
sentence has a learned vector.

### Demonstrations: what had to be right before the policy did anything

The first 160 layouts of scripted demonstrations (960 episodes, half a million steps) were not enough by
themselves, and not because of their number. Each line below is something that kept a policy from working, found
by looking at traces of what it did (`trace.jsonl` in every run folder):

| What the policy did | Cause | What was changed |
|---|---|---|
| stopped short of a part and stood still | the demonstrations pause (waiting on the gripper, a still second at the end of a step); seeing one moment at a time, the policy learned to stand still | pauses are left out of the training data, as in LIBERO's "no_noops" data (`plane_record.pausing`) |
| hovered above a part, going down and up | a hand that started low first rose, also right above the part, where it otherwise comes down | programs that depend only on where the hand is; old episodes begin after that rise (`late_start`) |
| went on to other steps, moved the wing when told to tighten | one layout in five was recorded under one sentence for the whole assembly, which teaches to read the step from the scene | those episodes carry their step's sentence; the sentence also goes to every action query |
| carried a held body back to the table | takeover episodes contained the repairs (lay an askew body flat first) under the step's sentence | repairs are not recorded (`make_ready`); old takeover episodes begin after them (`after_repairs`) |
| took the drill and put it straight back | holding the drill above its stand looks the same just after taking it and just before putting it back | putting the drill back became a step of its own, with its own sentence |
| let go 1 to 2 cm beside seats, holes and screw heads | the held part hides the target from the wrist camera; the front camera sees about 5 mm per pixel | the capture rules above |

### Takeover demonstrations (DAgger with programs as the expert)

`train/record_plane_fixes.py`. The policy is given a step's sentence on a new layout and works, unrecorded,
until the goal holds, it stops moving, its time is up, or (30 percent of the time) a moment picked at random.
If the goal does not hold, a person's hand sets fallen screws and a fallen drill right (`world.tidy()`, not
recorded), the programs make ready (not recorded) and then do the step (recorded). So the dataset gains the
situations the policy really gets into, with the way to the goal from them. The log of such a round is also a
test of the policy on layouts it has never seen.

What the policy did by itself in each round, on layouts it had never seen (`eval/plane_rounds.py`; tries that were
cut off at random are not counted):

| Round | Policy that tried | Layouts | Body | Tail screw | Tighten tail | Drill back | Wing | Wing screw | Tighten wing | Drill back |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | base demos only, 25000 steps | 35 | 1 of 22 | 3 of 20 | 1 of 23 | (one step with tightening) | 0 of 23 | 10 of 20 | 0 of 21 | |
| 2 | base demos only, 40000 steps | 30 | 16 of 21 | 4 of 17 | 0 of 19 | | 7 of 22 | 8 of 19 | 0 of 21 | |
| 3 | + round 1, repairs still inside | 32 | 11 of 22 | 9 of 18 | 1 of 18 | | 9 of 22 | 11 of 18 | 1 of 11 | |
| 4 | base demos only, 40000 steps | 83 | 20 of 28 | 23 of 31 | 1 of 59 | | 12 of 27 | 18 of 24 | 10 of 55 | |
| 5 | + rounds 1 to 4, eight steps | 47 | 26 of 39 | 34 of 38 | 32 of 38 | 38 of 43 | 14 of 32 | 28 of 35 | 35 of 40 | 39 of 41 |
| 6 | + rounds 1 to 5 (`small_v5`) | 135 | 60 of 95 | 86 of 106 | 78 of 113 | 119 of 125 | 46 of 110 | 87 of 109 | 87 of 102 | 118 of 122 |
| 7 | + rounds 1 to 6 (`small_v6`) | 135 | 67 of 101 | 97 of 109 | 96 of 112 | 121 of 126 | 63 of 104 | 95 of 111 | 98 of 105 | 121 of 122 |

The rounds differ in more than the policy: the body and wing rule came before round 2, the screw rule before
round 3 (8 mm) and round 4 (12 mm), the drill rules and the eight steps before round 5. So the table shows the
whole system getting there, not the policy alone. Rounds 1 to 4 gave 644 takeover episodes, round 5 another 136,
round 6 another 393, round 7 another 312. Rounds 5 to 7 ran under the same rules, on different layouts. From
round 5 to round 6 the rates did not rise; in round 7 most did, the top wing from 46 of 110 to 63 of 104.

### Two more rounds after the evaluation: `small_v6` and `small_v7`

Rounds 6 and 7 were recorded after the evaluation above, each with the newest policy, and the policy was trained
on from the one before with the new episodes added (20000 steps each). The same twenty layouts, no agent:

| Policy | Trained on | Alone: assembled | Alone: steps that hold, of 8 | First tries that reach the goal (script row) | Top wing, first try |
|---|---|---|---|---|---|
| `small_v5` | base + rounds 1 to 5, 2225 episodes | 4 of 20 | 3.2 | 131 of 160 | 9 of 20 |
| `small_v6` | + round 6, 2591 episodes | 6 of 20 | 4.0 | 144 of 160 | 13 of 20 |
| `small_v7` | + round 7, 2885 episodes | 13 of 20 | 5.8 | 145 of 160 | 17 of 20 |

- **The steady number is the first tries: 82, 90 and 91 percent.** Round 6 lifted the policy clearly; round 7
  mostly the top wing, which was the weak step.
- **The count of whole airplanes swings.** Eight steps at 90 percent each come to about 9 airplanes in 20 for
  both `small_v6` and `small_v7`; 6 was an unlucky draw and 13 a lucky one. The same policy on the same layout
  does not do the same thing twice (the simulation is not repeatable to the last digit): on layout 5115
  `small_v7` failed the first step in one run and did it in the other.
- **Five layouts (5115 to 5119) are hard for every policy**: one airplane in fifteen tries across the three.
- A policy at nine steps in ten still loses more than half its airplanes without a supervisor. The agent runs
  above were made with `small_v5` and were not repeated with the newer policies.

## Run it

Isaac Lab 2.3.2 with Isaac Sim 5.1 in `~/isaaclab-env`; the repo's own `.venv` for the agent's tools; Ollama with
`qwen3.8-agent` (see the README) for the agent. Everything from the repo's root.

    # the simulator behind the robot server, with the small policy inside it (it renders on the display card)
    ./run_plane.sh --seed 5100 --policy small:checkpoints/small_v5/policy.pt

    # one layout with the agent: new layout, agent, score, video  ->  runs/TAG.txt, runs/TAG.jsonl, runs/TAG.mp4
    LIMIT=1500 ./run_plane_case.sh 5100 TAG

    # the policy without an agent, on the same layouts (a second server, without the agent's cameras)
    ./run_plane.sh --seed 5100 --policy small:checkpoints/small_v5/policy.pt --port 8910 --no-agent-cameras --free-programs
    python3 eval/plane_eval.py --mode steps --seeds 5100:5120 --url http://127.0.0.1:8910 --tag alone
    python3 eval/plane_eval.py --mode steps --retries 2 --seeds 5100:5120 --url http://127.0.0.1:8910 --tag alone-retry2
    python3 eval/plane_eval.py --mode skills --tidy --seeds 5100:5120 --url http://127.0.0.1:8910 --tag skills

    # the table
    python3 eval/plane_table.py "agent-51*" runs/alone.jsonl runs/alone-retry2.jsonl
    python3 eval/plane_agent.py "runs/agent-51*.txt"          # what the agent did in each run
    python3 eval/plane_failures.py "runs/skills-51*"          # how the policy's failed tries ended

Without the simulator's description (the server hides the scene and pauses the policy when the gripper lets go):

    ./run_plane.sh --seed 5100 --policy small:checkpoints/small_v5/policy.pt --port 8910 --no-oracle
    PORT=8910 AGENT_DIR=agent_plane_pictures LIMIT=1500 ./run_plane_case.sh 5100 pict-5100     # Qwen's eyes only
    PORT=8910 AGENT_DIR=agent_plane_sight LIMIT=1500 ./run_plane_case.sh 5100 sight-5100       # the depth camera's measurement
    python3 eval/plane_verdicts.py "runs/sight-51*.frames"    # each go-on and try-again decision against the true scene

    # the two tests of seeing: the model on pictures, the measurement on the camera's data
    python3 eval/plane_probe.py make --seeds 5200:5240 --url http://127.0.0.1:8910     # pictures with the truth
    python3 eval/plane_probe.py ask                           # Qwen's answers            ->  runs/probe-paused.jsonl
    python3 eval/plane_probe.py sight --seeds 5200:5240 --url http://127.0.0.1:8910 --tag sight
    ~/isaaclab-env/bin/python eval/plane_sight_check.py --noise 0,2,4 --smooth 5       # again, without the simulator

    # the fixed script that goes by the measurement alone (server: --no-oracle --drill-signal --free-programs;
    # add --force-guard 2 for the guard from what the hand feels)
    python3 eval/plane_eval.py --mode measured --seeds 5140:5160 --url http://127.0.0.1:8910 --tag script-sight

GR00T N1.7 as the policy (its server from `~/Desktop/Isaac-GR00T`, 7 GB; `--guard` pauses a policy that shoves
the rack, the stand, the wheel base or a loose part across the table):

    CUDA_VISIBLE_DEVICES=0 ~/Desktop/Isaac-GR00T/.venv/bin/python robot/groot_server.py --model checkpoints/plane_v3/checkpoint-50000 --port 8000
    ./run_plane.sh --seed 5100 --policy groot --policy-port 8000 --guard
    LIMIT=3000 ./run_plane_case.sh 5100 gragent-5100

Making the policy:

    train/record_all.sh 2000 40 4 data/plane2                 # scripted demonstrations: 160 layouts, four simulators
    CUDA_VISIBLE_DEVICES=1 ~/isaaclab-env/bin/python train/train_small.py data/plane2/w* --out checkpoints/small_v1n
    train/record_fixes_all.sh 3100 40 4 data/plane_fix1 small:checkpoints/small_v1n/policy.pt    # a takeover round
    CUDA_VISIBLE_DEVICES=1 ~/isaaclab-env/bin/python train/train_small.py data/plane2/w* data/plane_fix1/w* \
        --out checkpoints/small_v2 --init checkpoints/small_v1n/policy.pt --steps 25000 --lr 1e-4 --boost 3
    python3 eval/plane_rounds.py data/plane_fix1              # what the policy did by itself in that round

`data/`, `checkpoints/` and `runs/` are not in git: recordings (about 20 GB), policies and run logs stay on this
machine.

## Files

| File | What it is |
|---|---|
| [robot/plane_parts.py](robot/plane_parts.py) | the parts as boxes and capsules, and where they fit |
| [robot/plane_world.py](robot/plane_world.py) | the scene in Isaac Sim: arm, table, parts, cameras, the rules |
| [robot/plane_programs.py](robot/plane_programs.py) | the programs: the eight steps, the repairs, `finish` |
| [robot/plane_policy.py](robot/plane_policy.py) | the policies as the server uses them: GR00T (client), the small policy, a scripted stand-in |
| [robot/small_policy.py](robot/small_policy.py), [train/train_small.py](train/train_small.py) | the small policy and its training |
| [robot/plane_record.py](robot/plane_record.py), [train/record_plane_demos.py](train/record_plane_demos.py), [train/record_plane_fixes.py](train/record_plane_fixes.py) | recording: scripted demonstrations, takeovers, and what is left out of them for training |
| [train/plane_to_lerobot.py](train/plane_to_lerobot.py), [train/finetune_groot_24gb.py](train/finetune_groot_24gb.py) | the same recordings as a GR00T dataset; fine-tuning GR00T N1.7 on a 24 GB card |
| [robot/plane_sight.py](robot/plane_sight.py) | the measurement: the top camera's colours and depth turned into where each part is and which steps hold |
| [mcp_plane.py](mcp_plane.py), [agent_plane/](agent_plane/) | the agent's tools, its guide and its recovery skill |
| [agent_plane_pictures/](agent_plane_pictures/), [agent_plane_sight/](agent_plane_sight/) | the same for the agent that is not told the scene: with pictures only, and with the measurement |
| [eval/plane_eval.py](eval/plane_eval.py), [eval/plane_table.py](eval/plane_table.py), [eval/plane_rounds.py](eval/plane_rounds.py) | runs without an agent, the results table, and the table of takeover rounds |
| [eval/plane_agent.py](eval/plane_agent.py), [eval/plane_failures.py](eval/plane_failures.py) | what the agent did in each run; how the policy's failed tries ended |
| [eval/plane_verdicts.py](eval/plane_verdicts.py) | each of the agent's decisions to go on or to try again, held against where the parts really were |
| [eval/plane_probe.py](eval/plane_probe.py), [eval/plane_sight_check.py](eval/plane_sight_check.py) | the two tests of seeing: Qwen on pictures, the measurement on the camera's data (and under depth noise) |
| [run_plane.sh](run_plane.sh), [run_plane_case.sh](run_plane_case.sh) | the simulator behind the robot server; one layout with the agent |
