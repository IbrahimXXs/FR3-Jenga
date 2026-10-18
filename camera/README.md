# D405 wrist camera: calibration board, hand-eye, tower placement

```bash
conda activate fr-jenga      # opencv-contrib 4.x, pyrealsense2, reportlab (pip install -e '.[camera]')
python camera/make_board.py              # -> camera/calibration_board_A4.pdf (print at 100 %)
python camera/00_check_camera.py         # D405 + board detection, no robot
python camera/01_handeye.py --freedrive  # camera pose in the gripper + board pose in the robot frame
python camera/02_tower_overlay.py        # live tower footprint on the table
```

1. **Print** `calibration_board_A4.pdf` at "Actual size", check the 100 mm bar with a ruler, glue it flat on stiff board.
2. **Tape it on the table** within the arm's reach, not where the tower will stand, and do not move it afterwards.
3. **`01_handeye.py`**: 15-25 samples, hold still for SPACE; vary height (20-40 cm), tilt (+-25 deg) and roll.
   It prints where the camera is relative to the flange and to the gripper TCP and writes
   `calibration/handeye.json` (also the board pose in the robot base frame). Aim for a board-position spread
   under 3 mm; `--resolve` re-solves saved samples.
4. **`02_tower_overlay.py`**: green square = tower footprint at the recommended pose from
   `results/push-study/summary.json` (override with `--distance/--lateral/--yaw`). Yellow = +-5 mm.

Frames: base = robot base, x forward; tower pose convention as in `fr_jenga.pushability.with_tower`
(centre `distance` ahead, `lateral` left, yaw counter-clockwise). The footprint is drawn in the plane of the
board, so the table must be flat and the board lying on it. The camera frame is x right, y down, z viewing direction.
`--freedrive` is damping-only torque control; it has not been exercised on the real robot yet.

## Print scale (important)

Every distance from the board pose scales with the printed square size. The first board was printed at 94.6 %
(23.65 mm squares, found with the D405's stereo depth: `board depth from pose fit / stereo depth` in
`04_intrinsics.py` was 1.046), which biased the first hand-eye result by 15-25 mm. Measure the 100 mm bar under
the board with a ruler and record it: `python camera/set_board_scale.py --bar-mm 94.6`, then
`python camera/01_handeye.py --resolve` (saved samples remember the scale they were taken with and are rescaled).
Reprinting at "Actual size" is cleaner. The factory intrinsics are as good as a fresh calibration
(`04_intrinsics.py`: held-out error 0.398 vs 0.397 px), so they are used as they are.
