# Task context

- The parts: `wheel_base` (red, with wheels and a tray), `body` (blue), `top_wing` (red plate with a hole and a white
  knob, by which the gripper takes it), `screw_1` to `screw_4` (grey, alike; they start in the `screw_rack`; two are needed, two are spare), `drill` (teal; it starts in the
  `drill_stand`). The holes are called `tail_hole` and `wing_hole`.
- Any screw fits either hole. The policy takes whichever it likes.
- Tightening: the drill's bit is held on the head of a screw that stands in its hole. The screw then sinks by
  10 mm and holds. A screw that is "not tightened" stands 10 mm high.
- Positions are in metres: +x away from the robot, +y the robot's left, +z up; the table top is z = 0.
  In the picture from the front the robot faces you: +y is image right, +x is towards you (image down).
- Gripper width: 0.08 open, below 0.002 closed on nothing, more when holding something.
- The alerts from `watch` catch only a still arm (stalled), an empty closed gripper (DROPPED, MISSED), a gripper
  that opens after holding something (LET GO) and, if this robot's drill reports, a screw driven down (SCREW DRIVEN).
  Anything else, such as handling the wrong part, you must notice yourself.
- The four screws look alike. `check_assembly` lists them by name with their places on the table (x, y to the
  centimetre), which is how you tell which one lies where. For the one in the gripper, programs take the name `held`.
- The policy was trained on scripted demonstrations of each step. It is known to fail some steps some of the time.
  Do not assume a motion that looks purposeful is the right one.
