# How the cameras find a can and tell that it lies down

A small pipeline to step through, cut out of the camera mode of this repo. It answers one question from
`runs/H1-g-t0-e17.mp4`: how did the program know, from cameras alone, that the can had fallen over?

Two looks at the same table are compared: look A, the scene as it starts (both cans standing), and look B, after one
can has been tipped over. The scene is staged: the can is laid on its side by hand in the simulator, at the place
where GR00T left it in the recorded run.

## The four steps

| Step | Script | What it does | Reads | Writes (in `data/lying_can/`) | The same thing in the repo |
|---|---|---|---|---|---|
| 01a | [01a_capture.py](01a_capture.py) | Four fixed cameras take a colour picture and a depth picture, for both looks. The only step with the simulator. | the simulator | `look_a.npz`, `look_b.npz`, `setup.json`, `truth.json` | `perception.capture` |
| 01b | [01b_outline.py](01b_outline.py) | SAM 3 outlines everything that fits a word. Five words are asked; an outline found under two words keeps the better one. The cans are kept. | `look_*.npz` | `outlines_*.npz`, `01b_look_*.jpg` | `sam3_server.py`, `perception.find` (first half) |
| 01c | [01c_points.py](01c_points.py) | Depth turns each outlined pixel into a 3D point in the room. The clouds of the cameras that lie in the same place are joined. | `look_*.npz`, `outlines_*.npz` | `things_*.npz`, `01c_look_*.jpg`, `01c_depth_look_*.jpg` | `perception.capture`, `perception.find` (second half) |
| 01d | [01d_lean.py](01d_lean.py) | Pairs the cans of look B with those of look A, turns each first cloud until it fits the later one, and reads the lean from that rotation. | `things_*.npz`, `truth.json` (only to compare, at the end) | `01d_fit.jpg` | `CameraWorld._update`, `camera_world.fit`, `CameraWorld.lean` |

The repo's files are [robot/perception.py](../../robot/perception.py), [robot/camera_world.py](../../robot/camera_world.py)
and [robot/sam3_server.py](../../robot/sam3_server.py). The scripts here copy their method but import nothing from
them, except that 01a uses the repo's simulator wrapper to build the scene.

## Run it

    ./study/lying_can/run.sh            # all four, about 32 seconds
    ./study/lying_can/run.sh 01c        # one step

In VS Code: Run and Debug, then one of `01a - lying can - capture two looks (simulator)`,
`01b - lying can - outlines from SAM 3`, `01c - lying can - outlines and depth to 3D points`,
`01d - lying can - fit the rotation, read the lean`. Each stops on its first line. 01b to 01d need only the files that
01a saved, so 01a has to run once. 01a uses the Python 3.8 of openpi-pytorch's LIBERO, the others the repo's `.venv`.

## What it finds

- **01b.** In the three cameras that look across the table a standing can is outlined with a score of 0.91 to
  0.95. The lying can gets 0.91 and 0.89 from two of them. From the third, the policy's own camera, it is "can"
  with 0.71 against "box" with 0.69: a close call. The camera above the table finds no can in either look: from
  straight above a standing can is only a lid, and in look B the arm hides the lying one.
- **01c.** Standing: 1080 and 1247 points from three cameras, about 6.3 by 6.6 cm wide and 8.0 cm high. Lying: 876
  points, 6.3 by 8.3 cm on the table and 6.5 cm high.
- **01d.** The fallen can: without any turn the two clouds are 6.6 mm apart on average; the best of 732 coarse
  orientations (lean 90 degrees) leaves 3.2 mm, the refined one 3.0 mm. Answer: moved 15 cm, leans 90 degrees, lying
  down. The other can: 0.2 mm without any turn, leans 0 degrees, standing.
- **Against the simulator.** Both middles are 2 mm from the simulator's positions, both leans within 1 degree
  (the simulator says 90.0 and 0.4).

## Things to know

- "Up" is not measured. The first look is taken to show the thing standing, and the lean is the turn from then to
  now. A thing that already lay down at the first look would count as standing.
- Height alone would nearly do here (8.0 cm standing, 6.5 cm lying), but not for a box that is as wide as it is
  high, and it says nothing about which way the thing fell. The programs need that direction to grasp it.
- The two cans are alike in colour and size: the first can fits either thing of look B equally well (0.14 and 0.14).
  The pairing is settled by the other can, which has not moved (0.00 against 0.19).
- Left out of this copy: the check for mirror images on shiny surfaces, things in the hand, and things that no
  camera sees any more.
- The depth pictures are exact and the cameras' poses are known exactly, as in the repo's camera mode. A real depth
  camera would add noise, and its pose would have to be calibrated.
- The programs take a lean of more than 50 degrees as "fallen over" (`cap_programs._raise_if_fallen`).
