# Step through cap_pick_and_place in the debugger

One debug entry that brings up the scene of `runs/H1-g-t0-e17.mp4` in camera mode and stops on the line that calls
`cap_pick_and_place`, so that the program can be followed line by line. Everything the program does runs in this one
process; only SAM 3 and cuRobo are separate servers, as in the real runs.

The moment of the call is staged: one can is put into the basket and the other is laid on its side on the table,
where GR00T had left them in the recorded run.

## Use it

1. Optional, saves about 85 seconds per start: `./study/pick_and_place/helpers.sh start` keeps the SAM 3 and
   cuRobo servers running between sessions (`stop` ends them). Without it, 02a starts them itself and they end
   with it.
2. Run and Debug: `02a - pick and place - stop at cap_pick_and_place`. It stops on line 1; press F5.
3. After the scene is set up it stops by itself on the call, line 136 of [02a_pick_and_place.py](02a_pick_and_place.py):
   `result = cap_programs.pick_and_place(robot, lying, target)`. The terminal shows the scene as the cameras see
   it and which can is the lying one. Press F11 to step into the program.

Without a debugger, `./study/pick_and_place/run.sh` runs the same thing through: about four minutes, of which
85 seconds are the helpers' start and two minutes the program.

## Where to put breakpoints

| What | Where |
|---|---|
| The program itself | `pick_and_place`, [cap_programs.py:242](../../robot/cap_programs.py#L242); its steps are in `body`, line 275 |
| Look first, run, look again, check | `_run`, [cap_programs.py:216](../../robot/cap_programs.py#L216) |
| Is it lying? Stand it up | `_raise_if_fallen` and `_raise_fallen`, [cap_programs.py:329](../../robot/cap_programs.py#L329) |
| The grasp, with its retries | `_grasp`, [cap_programs.py:49](../../robot/cap_programs.py#L49) |
| The candidate grips, from the can's points | `grasp_plans`, [libero_world.py:185](../../robot/libero_world.py#L185) |
| Carry (cuRobo) and put down | `_carry` and `_put`, [cap_programs.py:132](../../robot/cap_programs.py#L132) |
| The basket's inside, from depth points | `regions`, [camera_world.py:390](../../robot/camera_world.py#L390) |
| A look: pictures, SAM 3, points | `_look`, [camera_world.py:122](../../robot/camera_world.py#L122), and `find`, [perception.py:145](../../robot/perception.py#L145) |
| The check after letting go | `check`, [cap_programs.py:254](../../robot/cap_programs.py#L254) |

## Things to know

- The simulator runs on its own thread. A call such as `_go(...)` or `robot.set_gripper(...)` hands a motion to
  that thread and returns when the motion has ended, so stepping over such a line moves the arm. Lines of the form
  `robot._on_sim(lambda: ...)` run their inside on the simulator thread: to step into it, put a breakpoint there.
- Motions are limited by simulated steps, not by the clock, so waiting at a breakpoint does not time anything out.
- The run is not the same each time. Four runs of this script gave three outcomes, and in all four the simulator
  counted the task as solved, with both cans in the basket:
  - twice (once here, once in the debugger, both with freshly started helpers and the same numbers): the can ends
    up leaning 75 degrees inside the basket, and the program's own check says it failed, "can_1 ended up on: table
    or other surface, not on or in basket_1". A wrong verdict. Its cause is not established: two later runs set up
    to inspect it came out differently. The likely one, from the code and the last picture: the can leans against
    the basket's wall, its lowest end lies outside the inner three quarters of the basket's footprint, which is all
    that counts as "inside" (`regions` and `recall` in camera_world.py). To see it when it happens, stop in `check`.
  - once: the can stands upright in the basket, but the program reports "bottle_1 was pushed away ... leans 87
    degrees". That is the check doing its job: it had knocked the bottle over on the way.
  - once: the can stands upright in the basket and the program reports ok.
- Each run writes its log and pictures to `runs/debug-pick-<time>/` (`events.jsonl` has one line per grasp, plan
  and motion).
- Under the debugger everything is slower than the plain run, the search for grips most of all.
- Three settings of the debug entry are there for a reason. `guiEventLoop: none` and `MPLBACKEND=Agg`: when the
  debugger pauses it asks matplotlib (which the simulator's libraries import) for its window backend, and that is
  broken in this Python 3.8; the pause still worked, but a long error about `_tkinter` was printed each time.
  `subProcess: false`: otherwise the debugger also attaches to the SAM 3 and cuRobo servers that the script starts.
- Expressions while paused. Most `robot.…` calls (`robot.scene()`, `robot.look(...)`) wait for the simulator
  thread, which a pause freezes too, so typed into the Debug Console they used to hang ("did not finish after
  3.00 seconds"). The entry now sets `PYDEVD_UNBLOCK_THREADS_TIMEOUT=2`: when an expression has waited 2 seconds
  the other threads are let run until it has its answer. `robot.world.recall()`, `robot.world.regions()` and
  `robot.world.foot(name)` need no other thread and answer at once.
