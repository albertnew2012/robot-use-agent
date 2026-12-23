---
name: recover
description: Use after a dropped object, a missed grasp, a stall, a timeout or a wrong result, to repair the scene and let the policy continue.
---
First repair the scene, then let the policy do the work again. You choose what to handle; the policy handles it.

1. `stop_wam` if the policy is still running, then `check_scene`. Compare with the start and with the goal:
   what is where it should not be?
2. Repair only what stands between the scene and the goal. Leave everything else alone, even if it has moved a
   little or leans: every extra move can knock something over.
   - An object leans, has fallen, is in the wrong place or is stuck in the gripper: `cap_set_aside` puts it back
     where it started, or on a clear spot. The policy copes best with a scene that looks like the start.
   - Something occupies the place the object should go to: `cap_set_aside` that thing. If another object is in
     or on it, set that one aside first.
   - The wrong drawer is open: `cap_close_drawer`.
   - The arm is stretched, twisted or stuck and nothing else is wrong: `move_home`.
3. Hand back: `wam_act` with the task sentence. The programs leave the arm at home, which is where the policy
   starts best. Then `watch` and verify as usual. If the policy goes for the wrong object, `stop_wam`, then
   `approach_object` with the right one and `wam_act` again: it tends to take whatever is under the gripper.
4. If the policy fails at the same step again, do that step with a program instead, and do not hand back a third time:
   `cap_pick_and_place` to put an object on or in something, `cap_open_drawer` for drawers. If none fits (push, nudge,
   turn, tip over), look at `saved_programs`, or write one with `run_program`: short, one idea, and let it `fail`
   when it did not work. Give it a name with `save_as` if it could help another time.
5. `check_scene` until it matches the goal. A program that reports ok is not proof.
