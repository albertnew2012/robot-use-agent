---
name: recover
description: Use after a dropped part, a missed grasp, a stall, a timeout, a wrong part in the gripper or a step that ended wrong, to repair the scene and let the policy continue.
---
First repair the scene, then let the policy do the step again. You choose what to handle; the policy handles it.

1. `stop_wam` if the policy is still running, then `check_assembly`. What is where it should not be?
2. Repair only what stands between the scene and the goal of the step:
   - The gripper holds a screw or the drill and the step went wrong: `cap_put_back` with its name. (Not after
     a tightening step that reached its goal: there the drill belongs in the gripper, and step 4 or 8 is next.)
   - The gripper holds the body or the top wing and the step went wrong: `cap_put_down`.
   - A screw or the drill stands somewhere it does not belong: `cap_put_back` with its name.
   - After PUSHED: what was shoved stays where it is now (nothing puts the rack, the stand or the wheel base
     back). `move_home` to get the arm off it; a body or top wing that was pushed is taken from where it lies.
   - A screw lies on its side: it cannot be stood up again. If it lies on the airplane or in the way, `cap_clear`
     with its name; otherwise leave it. Two of the four screws are spare: the policy takes another from the rack.
   - The drill lies on its side: `cap_stand_drill` stands it back in its stand. If that fails because the drill
     lies against another part, `cap_clear` it to a free spot and `cap_stand_drill` once more. Then the step again.
   - The top wing is on the body BACKWARDS or not down between the ridges: `cap_take_off_wing`, then step 5 again.
   - The body is on the wheel base but not down in its tray: step 1 again.
   - The arm is stretched, twisted or stuck and nothing else is wrong: `move_home`.
3. Hand back: `approach_object` with the part the step starts with (body, a screw that is in the rack, drill or
   top_wing), then `wam_act` with the sentence of the step. The policy tends to take what is under the gripper.
4. If the policy fails at the same step a second time, do that step with `cap_do_step`, and go on with the next.
   `cap_do_step` starts from wherever things stand: it uses the right part if the gripper holds it, puts a wrong
   one away, and clears a screw that lies on the airplane. It rights a body that lies flat on its side, but not one that leans on another part. It cannot reach an
   airplane that was pushed to the far edge of the table, or take a wing whose knob is jammed against another
   part: if it reports one of these, say that the assembly failed and why.
5. `check_assembly` until it shows the goal of the step. A program that reports no error is not proof.
