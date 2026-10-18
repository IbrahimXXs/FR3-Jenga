# Wrist-camera survey of the marked tower

The physical tower: 54 blocks of 152 x 50 x 30 mm, an ArUco sticker (20 mm, `DICT_5X5_250`)
on each 50 x 30 mm end face, 108 markers. `Markers/make_aruco_sheet.py` numbers them so that
block `n` (1-based, bottom layer first, slots in layer order) owns IDs `2(n-1)` ("A") and
`2(n-1)+1` ("B"). The simulation assumes A is the block's local -x end and B its +x end
(`src/fr_jenga/markers.py`); change it there if your stickers went on the other way round.

```bash
conda activate fr-jenga
fr-jenga survey --config configs/survey.json            # plan, render, verify (~20 s on 32 cores)
fr-jenga survey --distance 0.5 --yaw 45                 # same, from the command line
fr-jenga survey --sweep --distances 0.4 0.5 0.6 --yaws 0 45   # compare tower placements
fr-jenga run --config configs/tower-real.json           # the 54-block tower with the pusher
```

`survey` writes `viewpoints.json`, `report.md`, `coverage.png`, `scene.xml` (open it with
`python -m mujoco.viewer`; stickers are real textures) and `renders/view_NN.png`.

## What is computed

1. **Candidates**: camera poses aimed at every marker from 2 distances x 5 azimuths x 3
   elevations (3240 poses), each tried with 4 camera rolls and several IK starts.
2. **Reachability**: damped-least-squares IK on the camera frame with the FR3 joint limits minus
   0.25 rad, no joint further than 1.8 rad from the HOME posture, and 20 mm clearance between
   arm/camera and table, tower, pedestal; arm self-collision is rejected.
3. **Readability** at each reachable pose: depth 0.10-0.45 m, incidence <= 60 deg, all corners
   12 px inside the image, shortest side >= 24 px, and unobstructed rays to the centre and
   corners (the tower occludes its own far faces).
4. **Plan**: greedy cover until every marker is read in `views_per_marker` (2) viewpoints,
   ordered as a nearest-neighbour tour from HOME; each leg is a checked straight joint move or an
   RRT-connect path (`approach_waypoints_q`).
5. **Check**: each viewpoint is rendered from the MuJoCo wrist camera, read with OpenCV, and the
   `solvePnP` marker poses are compared with truth.

Joint angles in `viewpoints.json` use the real FR3 convention (the Menagerie FK reproduces the
libfranka flange pose for the ready pose, asserted in `tests/test_survey.py`), and poses are
given in the robot base frame, so they can be sent to the robot as joint targets.

## Result for the robot-to-tower placement

Tower centre 0.50 m in front of the base, rotated 45 degrees (`results/survey-d050-yaw45`):
108/108 markers and 54/54 blocks readable, 16 viewpoints, every marker read at least twice,
251/251 predicted readings decoded in the rendered check (median marker position error 2 mm).

Rotating the tower matters because the base is fixed: with the faces square to the robot
(yaw 0) the far +x face can never be seen (at most 81-104 of 108 markers depending on
distance). At 45 degrees every face is seen obliquely from one side. In the sweep
(`--distances 0.4..0.6 --yaws 0 20 35 45`) yaw 45 reads all 108 at every distance from 0.40
to 0.60 m; yaw 0 never does.

## Assumptions to confirm on the real setup

* **Camera mount**: D405 on the flange axis, 50 mm out, looking along it, with a 42 x 42 x 23 mm
  housing and a thin bracket as collision proxies. The real bracket is not in this repo; set
  `camera.mount_position` / `mount_rpy_deg` (flange frame) to the hand-eye result.
* **Intrinsics**: 58 deg vertical field of view (fx = fy = 649 px at 1280x720) is nominal;
  use the values `Markers/Marker-check.py` prints.
* **Scene**: robot base at table height, one table under robot and tower, no Franka Hand, no cables,
  block mass 0.12 kg (not weighed), nominal wood friction.
* Rendering is an ideal pinhole with no noise, blur, glare or lighting changes, so real readability
  will be lower, especially near the 60 deg incidence and 24 px limits.
* Collision clearance is against modelled geometry only. Check the first run of any viewpoint at
  low speed (see `franka/README.md`) before trusting it.
