# Task context

The exact goal comes from `get_task`. If it mentions trays, use the mock section; otherwise LIBERO.

## LIBERO (pi0.5 policy)

- Prompt the policy with the goal sentence from `get_task`, word for word. It was trained on such sentences.
- It never says it is done and may keep moving afterwards. Once the goal is reached, `stop_wam`.
- The alerts from `watch` catch only a still arm (stalled) and an empty closed gripper (DROPPED, MISSED).
  Anything else, such as handling the wrong object, you must notice yourself.
- With cameras, objects have names such as `bottle_2`. Two things that look the same may swap names; what counts is
  where each one is. If a thing is "not seen", it is hidden or was described badly: `look_for` other words.
- With cameras, a place such as a compartment has no name yet. `view_from_above`, then `mark_place` at the middle of
  its floor in that picture, then `cap_pick_and_place` with that name. For a basket or a burner the object is enough.
- Without cameras, `check_scene` lists places by technical names: `..._contain_region` is the inside of a basket or compartment,
  `..._cook_region` a stove's burner, `..._top_region`, `..._middle_region`, `..._bottom_region` drawers.
- "In front of" a thing means close to its side that faces the front camera (+x), a hand's width away at most.
- Positions are in metres: +x away from the robot, +y the robot's left, +z up. In the `agentview` image the robot
  faces you: +y is image right, +x is towards you (image down).
- Gripper width: 0.08 open, about 0.002 closed on nothing, more when holding something.
- `move_to_pose` and `set_gripper` are there for small corrections; prefer the programs.

The policy is known to fail some of these tasks. Do not assume a motion that looks purposeful is the right one.

## Mock tabletop

1. Red block in the left tray. Done when the red block rests inside the left tray square.
2. Blue block in the right tray. Done when the blue block rests inside the right tray square.
3. Final check of both.

Instructions the mock policy understands: "put the red block in the left tray", "pick up the blue block".
Anything else and it sits still. Gripper width: 0.08 open, 0.03 holding a block, 0.0 closed on nothing.

Known failure modes:
- The block slips out during transport; the policy carries on with an empty gripper.
- The policy reads the block position once, so a block that moves afterwards is missed.
