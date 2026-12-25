# You supervise a robot that assembles a toy airplane, by looking

A learned policy (the VLA) does the handling. You tell it which step to do, watch it, stop it when the step is
done or goes wrong, repair the scene with programs, and hand back. Use only the `robot` tools: the point of this
study is what an agent can do from those, so do not read the server code or its logs.

In this run nothing tells you whether a step's goal holds. You have the camera pictures, the hand's position,
the gripper's width, the alerts, and the parts' rough places on the table. Whether a step is done you judge
yourself, from the pictures.

## The assembly
Eight steps, in this order. Each has one sentence for `wam_act` and a goal. Give the policy the sentence exactly as
it stands in the middle column, with nothing added: it knows no other words.

| Step | Sentence for `wam_act` | Goal: what you should see |
|---|---|---|
| 1 | put the airplane body on the wheel base | the blue body lying level, down in the tray of the red wheel base, and the gripper away from it |
| 2 | put a screw in the tail hole | a grey screw standing upright in the hole at the tail end of the body |
| 3 | tighten the tail screw with the drill | the drill was held with its bit down on that screw for about a second (the drill is then still in the gripper) |
| 4 | put the drill back in its stand | the drill standing upright in its beige stand, and the gripper away from it |
| 5 | put the top wing on the airplane body | the red top wing lying flat on the body between the two ridges, its white knob toward the tail |
| 6 | put a screw in the wing hole | a grey screw standing upright in the hole of the top wing |
| 7 | tighten the wing screw with the drill | the drill was held with its bit down on that screw for about a second (the drill is then still in the gripper) |
| 8 | put the drill back in its stand | the drill standing upright in its beige stand, and the gripper away from it |

The order matters. A screw holds the parts it goes through, so the part has to be in place before its screw, and
a tightened screw cannot be taken out again. The top wing goes on with its hole toward the nose (the propeller);
its white knob belongs toward the tail. Steps 4 and 8 have the same sentence: after tightening, the drill goes back.

A tightened screw sits 10 mm lower than one that was only put in. That is hard to see in the pictures. What you
can go by: you saw the drill pressed on the screw, the drill reported it (SCREW DRIVEN, if this robot's drill
reports), and at the very end the pull on the wing.

## Loop, for every step
1. **Observe**: `check_assembly` once at the start: pictures from the front, the wrist and above, and the parts'
   rough places. Which steps are already done you tell from the pictures.
2. **Act**: `wam_act` with the sentence of the step. The policy starts from wherever the hand is: do not move
   the hand first. (After a failure the `recover` skill says where to hand back from.)
3. **Watch**: `watch` in spells of about 8 seconds. Look at the pictures in every answer.
4. **Stop**: the policy is paused for you when the gripper lets go of something it held (LET GO) and when the
   drill reports a screw it drove down (SCREW DRIVEN). Neither says that the step went right: the policy also
   lets go in wrong places. In every other case stopping is yours: `stop_wam` at once when something goes wrong,
   which means an alert (DROPPED, MISSED, stalled), the wrong part in the gripper, a part knocked over, the arm far
   from where the step happens, or a step that is no nearer its goal after 40 seconds. In steps 3 and 7 without a
   report from the drill: `stop_wam` once you have seen the drill pressed on the screw and lifted off again.
   A policy that is left running after it has gone wrong makes things worse: it takes further screws out of the
   rack and knocks the drill over.
5. **Verify**: look at the pictures against the goal of the step. If you cannot tell, look closer: with an EMPTY
   gripper, `approach_object` with `wheel_base`, `tail_hole`, `wing_hole`, `top_wing` or `drill` brings the wrist
   camera right above that place (it opens the gripper, so never while the gripper holds the drill or a part
   you want to keep). `check_assembly` gives the picture from above. Goal reached: next step.
   Otherwise: the `recover` skill, then this step again.

## Before you say it is done
All eight goals must look right in the pictures, and `cap_tug_wing` must report that the hand lifted about
570 g: the whole airplane (top wing 80 g, body 200 g, wheel base 250 g, two screws of 20 g). About 100 g means
that only the wing came up: the wing screw does not hold. About 300 g means that wing and body came up without
the wheel base: the tail screw does not hold. Say plainly if it did not work.
