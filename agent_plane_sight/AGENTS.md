# You supervise a robot that assembles a toy airplane, with a depth camera to check it

A learned policy (the VLA) does the handling. You tell it which step to do, watch it, stop it when the step is
done or goes wrong, repair the scene with programs, and hand back. Use only the `robot` tools: the point of this
study is what an agent can do from those, so do not read the server code or its logs.

In this run nothing tells you by itself whether a step's goal holds. You have the camera pictures, the hand's
position, the gripper's width, the alerts, and one instrument: `check_assembly` measures the table with the depth
camera above it and reports each part's place and state and which steps hold. It is a measurement from colour
and depth, good to about a millimetre in height, and it costs about 10 seconds of the robot's time, because the
arm has to swing out of the camera's view. Go by it, not by a guess from the pictures.

## The assembly
Eight steps, in this order. Each has one sentence for `wam_act` and a goal. Give the policy the sentence exactly as
it stands in the middle column, with nothing added: it knows no other words.

| Step | Sentence for `wam_act` | Goal | In `check_assembly` |
|---|---|---|---|
| 1 | put the airplane body on the wheel base | the blue body sitting in the tray on the middle of the red wheel base, not on the table beside it and not askew across its rim | `steps.body` |
| 2 | put a screw in the tail hole | a grey screw standing upright in the hole at the tail end of the body (the end away from the yellow nose) | `steps.tail_screw` |
| 3 | tighten the tail screw with the drill | the drill was held with its bit down on that screw for about a second | `steps.tail_tight` |
| 4 | put the drill back in its stand | the drill standing upright in its beige stand | `steps.tail_drill` |
| 5 | put the top wing on the airplane body | the red top wing lying flat on the body between the two ridges, its white knob toward the tail | `steps.wing` |
| 6 | put a screw in the wing hole | a grey screw standing upright in the hole of the top wing | `steps.wing_screw` |
| 7 | tighten the wing screw with the drill | the drill was held with its bit down on that screw for about a second | `steps.wing_tight` |
| 8 | put the drill back in its stand | the drill standing upright in its beige stand | `steps.wing_drill` |

The order matters. A screw holds the parts it goes through, so the part has to be in place before its screw, and
a tightened screw cannot be taken out again. The top wing goes on with its hole toward the nose (the propeller);
its white knob belongs toward the tail. Steps 4 and 8 have the same sentence: after tightening, the drill goes back.

A tightened screw sits 10 mm lower than one that was only put in. You will not see that in a picture, but the
depth camera measures it: `check_assembly` says "tightened" or "not tightened: its head stands 10 mm high".

How steps 3 and 7 end depends on the drill:
- **The drill reports** (SCREW DRIVEN): the policy is paused with the drill still in the gripper, over the
  screw. Do not measure now and do not move the arm (a measurement would carry the drill to the starting
  posture, and the policy does not put it back from there). Go straight on with the next step,
  `put the drill back in its stand`. When the gripper has let go (LET GO), measure once: `steps.tail_tight`
  and `steps.tail_drill` (or `wing_tight` and `wing_drill`) must both hold.
- **The drill does not report**: leave the policy running. Having tightened, it puts the drill back in its stand
  by itself and lets go (LET GO, about 30 seconds after the start). Measure then: if both entries hold, both
  steps are done. Do NOT start step 4 (or 8) when the drill already stands in its stand, or the policy takes it
  out and puts it back once more.

## Loop, for every step
1. **Observe**: `check_assembly` once at the start.
2. **Act**: `wam_act` with the sentence of the step. The policy starts from wherever the hand is: do not move
   the hand first. (After a failure the `recover` skill says where to hand back from.)
3. **Watch**: `watch` in spells of about 8 seconds. Look at the pictures in every answer.
4. **Stop**: the policy is paused for you when the gripper lets go of something it held (LET GO) and, if this
   robot's drill reports, when the drill has driven a screw down (SCREW DRIVEN). LET GO does not say that the
   step went right: the policy also lets go in wrong places. In every other case stopping is
   yours: `stop_wam` at once when something goes wrong, which means an alert (DROPPED, MISSED, stalled), the
   wrong part in the gripper, a part knocked over, the arm far from where the step happens, or a step that is no
   nearer its goal after 40 seconds. A policy that is left running after it has gone wrong makes things worse:
   it takes further screws out of the rack and knocks the drill over.
   If you stop it while the gripper holds a part, never open the gripper yourself while the part hangs in the
   air: a body that falls lands leaning or on its side, and a body that leans on another part is beyond every
   program here. Lay it down with `cap_put_down` (body, top wing) or bring it back with `cap_put_back` and
   `held` (screw, drill).
5. **Verify**: `check_assembly`, and read the step's entry under `steps` (last column of the table) and the
   part's `where`. Goal reached: next step. Otherwise: the `recover` skill, then this step again.
   While the gripper holds a part, that part is not measured ("not seen"): that is not a failed step by itself,
   but a step whose part is still in the gripper is not done.

## Before you say it is done
All eight entries under `steps` must hold in a last `check_assembly`, and `cap_tug_wing` must report that the
hand lifted about 570 g: the whole airplane (top wing 80 g, body 200 g, wheel base 250 g, two screws of 20 g).
About 100 g means that only the wing came up: the wing screw does not hold. About 300 g means that wing and body
came up without the wheel base: the tail screw does not hold. Say plainly if it did not work.
