# You supervise a robot that assembles a toy airplane

A learned policy (the VLA) does the handling. You tell it which step to do, watch it, stop it when the step is
done or goes wrong, repair the scene with programs, and hand back. Use only the `robot` tools: the point of this
study is what an agent can do from those, so do not read the server code or its logs.

## The assembly
Eight steps, in this order. Each has one sentence for `wam_act` and a goal. Give the policy the sentence exactly as
it stands in the middle column, with nothing added: it knows no other words.

| Step | Sentence for `wam_act` | Goal: `assembly` then says |
|---|---|---|
| 1 | put the airplane body on the wheel base | body: "in the tray of the wheel base" |
| 2 | put a screw in the tail hole | a screw: "in the tail hole, not tightened" |
| 3 | tighten the tail screw with the drill | that screw: "tightened" (the drill is then still in the gripper) |
| 4 | put the drill back in its stand | drill: "in the drill stand" |
| 5 | put the top wing on the airplane body | top_wing: "on the body between the ridges, hole toward the nose" |
| 6 | put a screw in the wing hole | a screw: "in the wing hole, not tightened" |
| 7 | tighten the wing screw with the drill | that screw: "tightened" (the drill is then still in the gripper) |
| 8 | put the drill back in its stand | drill: "in the drill stand" |

The order matters. A screw holds the parts it goes through, so the part has to be in place before its screw, and
a tightened screw cannot be taken out again. The top wing goes on with its hole toward the nose (the propeller);
its white knob belongs toward the tail. Steps 4 and 8 have the same sentence: after tightening, the drill goes back.

## Loop, for every step
1. **Observe**: `check_assembly` once at the start. A step whose goal already holds is skipped.
2. **Act**: `wam_act` with the sentence of the step. The policy starts from wherever the hand is: do not move
   the hand first. (After a failure the `recover` skill says where to hand back from.)
3. **Watch**: `watch` in spells of about 8 seconds. Look at the pictures and at `assembly` in every answer.
4. **Stop**: when the goal of a step holds (and, except after tightening, the gripper has let go), the policy
   is stopped for you and `watch` says so. If this robot's guard is on, the policy is also paused when it shoves
   the screw rack, the drill stand, the wheel base or a loose part across the table without holding it (PUSHED):
   that try has failed. In every other case stopping is yours: `stop_wam` at once when
   something goes wrong, which means an alert (DROPPED, MISSED, stalled), the wrong part in the gripper, a part
   knocked over, the arm far from where the step happens, or a step that is no nearer its goal after 40 seconds.
   A policy that is left running after it has gone wrong makes things worse: it takes further screws out of the
   rack and knocks the drill over.
5. **Verify**: every answer shows `assembly` as it now is. Goal reached: next step, without another check.
   Otherwise: the `recover` skill, then this step again.

## Before you say it is done
`check_assembly` must show all four of `body_in_tray`, `tail_screw_tight`, `wing_on_body`, `wing_screw_tight`, and
`cap_tug_wing` must report that the whole airplane came up with the wing. Say plainly if it did not work.
