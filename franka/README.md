# Franka FR3 control examples

Small, safe-by-default scripts for the real FR3 over FCI. They live in the `fr-jenga`
conda env (`pylibfranka`, `franky-control`, `panda-python` installed). Every script that
moves the robot prints its plan and waits for you to type `go` (skip with `-y`).
Excursions are capped at 0.2 rad / 3 cm and speeds are low.

```bash
conda activate fr-jenga
python franka/00_check_connection.py          # read-only, robot does not move
```

The robot is expected at `172.16.0.2` (your PC on `172.16.0.1/24`); override with
`--ip` or `FRANKA_IP`. FCI must be active in Desk, the brakes unlocked (white light),
and the external enabling device / user stop within reach.

## Which library

| Library | FR3 (system 5.10.0) | Use it for |
| --- | --- | --- |
| `franky` 2.0 (libfranka 0.21.2) | works | Smooth, reactive high-level motions (`robot.move(...)`); start here |
| `pylibfranka` 0.21.3 (official) | works | Your own 1 kHz loop: position/velocity/torque commands |
| `panda-python` 1.0 (libfranka 0.9.2) | **does not work** | Original Panda only. It fails with `Incompatible library version (server 10, library 5)`. |
| `franka_ros2` (humble branch 2.7.1, libfranka 0.20.4) | built, tested in fake hardware only | ROS 2 Humble controllers and MoveIt; see below |

Use one of the libraries per Python process: each bundles its own libfranka.

## Control modes and examples

| Mode | What you send | Script |
| --- | --- | --- |
| Joint position (motion generator) | target `q` (7) | `01_franky_joint_position.py`, `04_pylibfranka_joint_position.py` |
| Cartesian pose (motion generator) | target EE pose | `02_franky_cartesian_pose.py` |
| Joint velocity (motion generator) | `dq` (7) | `03_franky_velocity.py` (first half) |
| Cartesian velocity (motion generator) | twist `[v, w]` in base frame | `03_franky_velocity.py`, `05_pylibfranka_cartesian_velocity.py` |
| Torque control | joint torques `tau` (gravity is compensated for you) | `06_pylibfranka_torque.py` |
| Read-only wrench / guarded push | none / Cartesian velocity | `07_wrench_monitor.py`, `08_push_probe.py` |

Motion generators are tracked by the robot's internal controller, which is **joint
impedance** or **Cartesian impedance** (`ControllerMode` in pylibfranka; franky uses
joint impedance by default). That is where the built-in compliance comes from. Torque
control bypasses it: you write your own impedance/force/admittance law, at higher risk.

Run the tiny movements, in this order (each is about 1 cm or 0.1 rad and returns to the start):

```bash
python franka/01_franky_joint_position.py     # joint 7 +0.1 rad and back
python franka/02_franky_cartesian_pose.py     # tool +2 cm in z and back
python franka/03_franky_velocity.py           # joint 7 at 0.05 rad/s, tool at 1 cm/s
python franka/04_pylibfranka_joint_position.py        # 1 kHz loop, raised-cosine on joint 7
python franka/05_pylibfranka_cartesian_velocity.py    # 1 kHz loop, ~1.3 cm rise and back
python franka/06_pylibfranka_torque.py        # soft torque PD, joint 7 +-0.05 rad
```

Minimal franky use:

```python
import franky
robot = franky.Robot("172.16.0.2", realtime_config=franky.RealtimeConfig.Ignore)
robot.relative_dynamics_factor = 0.05
robot.move(franky.JointMotion(franky.JointState(q_target)))
robot.move(franky.CartesianMotion(franky.RobotPose(franky.Affine(xyz, quat_xyzw)), franky.ReferenceType.Absolute))
```

Minimal pylibfranka loop (you own timing and continuity):

```python
import pylibfranka as pf
robot = pf.Robot("172.16.0.2", pf.RealtimeConfig.kIgnore)
control = robot.start_joint_position_control(pf.ControllerMode.JointImpedance)
while True:
    state, period = control.readOnce()
    cmd = pf.JointPositions(next_q)          # must be continuous with state.q
    cmd.motion_finished = done
    control.writeOnce(cmd)
    if done: break
```

## Real-time setup on this PC

Installed: a `realtime` group (you are in it) with `rtprio 99` / `memlock` limits in
`/etc/security/limits.d/99-realtime.conf`, and a `cpu-performance.service` that sets the
governor to `performance` at boot. **Log out and back in** for the group to take effect;
`ulimit -r` should then print 99.

Not installed: a PREEMPT_RT kernel. Ubuntu's archive has none and it needs an Ubuntu Pro
subscription (`sudo pro attach <token>; sudo pro enable realtime-kernel`). The NVIDIA 580
driver here also does not support RT kernels out of the box, so switching kernels could
break the display; do it deliberately. Until then the examples pass `RealtimeConfig`
ignore so they run anyway, but a late packet makes the robot stop with
`communication_constraints_violation` or `discontinuity` (recover with
`robot.recover_from_errors()` in franky or `robot.automatic_error_recovery()` in
pylibfranka; the scripts do this at start). Tiny, slow moves usually survive; do not try
fast motions or long torque control on the stock kernel. `00_check_connection.py` reports
kernel and governor.

## Jenga push and force feedback

`07_wrench_monitor.py` (read-only) and `08_push_probe.py` (moves) test whether the FR3's
estimated external force can see a gentle push on a block. The FR3 has no tool force
sensor: `O_F_ext_hat_K` is estimated from the joint torque sensors. At rest the estimate has
about 0.04 N noise and a 0.5-1.2 N offset that must be subtracted.

Measured on this robot (free space, nothing touching): joint friction holds the tool still
at creep speeds (3 mm/s never moved it) and, once moving at 10 mm/s, the force estimate reads
about -2.3 N going up and +2.2 N going down. So a push has to be found as a *deviation from the
moving free-space level*, which `08_push_probe.py` measures in a run-up before detection.

1. Measure the noise floor, then poke the tool: `python franka/07_wrench_monitor.py`. It opens a live window (time graphs of force, moment and the 7 joint torques, plus the arm coloured by which joint sees the force, with a force arrow at the tool; press `t` to re-tare) and saves `wrench.csv`/`wrench.png` to `results/franka-wrench-<time>/`. Use `--no-gui --seconds 20` to only save.
2. Hand-guide the tool tip to at least 35 mm in front of the block face (the first 25 mm are a free-space calibration) (ROS free-drive demo, then Ctrl+C; the arm holds its pose) and keep all joints away from their limits (`00_check_connection.py` prints the margin). Pick the push direction in the base frame (x forward, y left, z up).
3. First run it in free space (nothing in front) to see the false-alarm level, then push:
   `python franka/08_push_probe.py --direction 1 0 0 --stop-force 1.0`.
   A live window opens (deviation from the free-space level with the stop thresholds, raw force,
   travel and lead; the header turns green once detection is armed and red on stop) and stays open
   after the run (`--no-live` to skip it). It calibrates the moving force level over the first 25 mm (a line fitted over the last 8 mm, because the level keeps settling and drifting after breakaway),
   then stops at `--stop-force` deviation of the force estimate (the lead channel only with `--lead-stop`), at
   `--max-travel` (default 80 mm, max 100 mm), or when a joint nears its limit, then holds still for `--dwell` seconds (default 2) while still logging the force, retracts, and
   writes `results/franka-push-<time>/` with `push.csv`, `summary.json` and `push.png`.

   **Reference mode (recommended, much more sensitive):** first run once *without the block* from your start pose,
   `python franka/08_push_probe.py --direction 1 0 0 --stop-force 5`, which records the free-space force and lead
   versus travel and returns to the start. Then put the block in (do not move the arm: the start pose must match
   within 3 mm) and run
   `python franka/08_push_probe.py --direction 1 0 0 --stop-force 0.5 --reference results/franka-push-<reference run>`.
   The script subtracts the reference by travel, which cancels the friction drift; only a constant offset to the
   reference is fitted over the first 20 mm. On this robot two runs differed by a constant 0.4-0.6 N with only
   about 0.12 N scatter around it, so about 0.5 N is resolvable. Use the same speed, stiffness and tool load.
4. Plot against time, or overlay runs (a free-space run on top of a block run): `python franka/09_plot_push.py` (newest run), `python franka/09_plot_push.py results/A results/B`, add `--x travel` to align by tool position. Each run also saves its own `push.png`.

Start with a top-layer block and a small `--stop-force`. Set the tool mass in Desk (or
`--load-mass`) first. Only one FCI client may be connected: stop the ROS launch before running
these. The script sets the robot's Cartesian stiffness itself (3000 N/m; settings persist on
the robot). Free-space motion was verified on the robot; the detection logic has only been
tested against a simulated wall.

## Unlocking and FCI from Python

```python
import franky
with franky.Desk("172.16.0.2", "<desk user>", "<desk password>") as desk:
    desk.unlock_brakes()
    desk.enable_fci()
```

## franka_ros2 (ROS 2 Humble)

Installed with `sudo apt` from the ROS 2 repo: `ros-humble-ros-base`, `ros-dev-tools`,
`ros-humble-libfranka` (0.20.4), `ros-humble-moveit`, `ros2-control(lers)`, rviz2 and
build dependencies. franka_ros2 itself (branch `humble`, 2.7.1) plus `franka_description`
2.8.1 are built from source in `~/franka_ros2_ws` (the apt `franka-msgs`/`franka-description`
were removed because they shadow the newer in-tree `franka_msgs`). The v3.x releases
target ROS Jazzy and do not build on Humble. Rebuild with `~/franka_ros2_ws/build.sh`.

Use it from a shell where conda is **not** active (ROS needs the system Python):

```bash
conda deactivate
source ~/franka_ros2_ws/env.sh
ros2 launch franka_bringup example.launch.py controller_names:=gravity_compensation_example_controller
# other controllers are listed in franka_bringup/config/controllers.yaml:
# joint_position_example_controller, cartesian_velocity_example_controller, move_to_start_example_controller, ...
```

The robot IP and options (`load_gripper`, `use_rviz`, namespace `NS_1`) come from
`franka_bringup/config/franka.config.yaml`; pass your own with `robot_config_file:=...`.
Tested only with `use_fake_hardware: "true"` (controllers reach `active`); it has not been
run against the real arm. Real examples move the robot, so start with
`gravity_compensation_example_controller`, which is free-drive (the arm becomes
back-drivable, so support it) and keep the stop button in reach. Without the RT kernel expect
the `Could not enable FIFO RT scheduling` warning until you log in again, and
possible communication errors.

## What the force estimate can and cannot see

Measured on this robot with `08_push_probe.py`: while moving at 10 mm/s the force estimate carries a
friction bias of 3-5 N that flips sign with the direction of motion, settles over roughly the first
10-15 mm after breakaway, drifts 0.1 N/mm or so while settling, and differs by up to 1.5 N between runs
early in the stroke (under 0.1-0.5 N after 14 mm). Stationary offsets also change between runs
(-0.9 N to +1.0 N), so they are not a usable reference. Practical sensitivity is about 1 N. A block that
slides at 0.1-0.3 N is below that; a block that stops the tool (several N) is clearly visible. For
forces of a few hundred mN while moving, an external force/torque sensor at the wrist is needed.

## Twin + real survey (`11_dual_view.py`)

Plans a survey of the virtual tower (Franka Hand modelled, OMPL RRTConnect, `src/fr_jenga/planner.py`) and
runs it on the MuJoCo twin and, with `--ip`, on the real robot at the same time from one command stream
(`src/fr_jenga/dual.py`: rest-to-rest quintic at 1 kHz, checked sample by sample, measured joints compared with
the command, abort at 0.08 rad). The tower is not placed: motions avoid it virtually.

```bash
python franka/11_dual_view.py --plan-only                      # twin-only plan, nothing moves
python franka/11_dual_view.py                                  # twin + viewer only
python franka/11_dual_view.py --ip 172.16.0.2 --plan-only      # reads the real pose, plans, no motion
python franka/11_dual_view.py --ip 172.16.0.2 --views 2 --speed 0.1 --camera   # first real test
```

Unknown obstacles go in `configs/survey-real.json` as `planning.keep_out` boxes `[x, y, z, hx, hy, hz]`
in the robot base frame (z = 0 at the table). The wrist joint (7) turns up to 2 rad between views; watch the camera cable.

## Scan demo video (`13_scan_demo.py`)

Runs the full viewpoint tour (tower assumed standing, every leg checked against it) and records a 1080p video: the
simulated robot and tower, the real D405 feed and the simulated camera feed with live ArUco detection, and a
coverage grid of the 108 markers. `python franka/13_scan_demo.py --ip 172.16.0.2` (real) or without `--ip`
(twin only). Output: `results/scan-demo-<time>/demo.mp4`, per-view snapshots and `scan.json` (IDs read by each
camera against the prediction). The 1 kHz control process is pinned to its own CPU core (`DualArm`), which is what
keeps libfranka from rejecting a leg while the recorder is busy.

## Scan dataset and tower reconstruction (`14_capture_scan.py`, `scripts/reconstruct_tower.py`)

`python franka/14_capture_scan.py --ip 172.16.0.2 -y` runs a 3x-redundant viewpoint tour with the tower standing and saves
8 D405 frames per viewpoint plus the joint angles measured before/after (the arm must be still). If the camera drops it
waits for you to re-plug it with the arm standing still. `python scripts/reconstruct_tower.py results/scan-data-<time>`
then builds the tower with no assumed block order (see `src/fr_jenga/reconstruct.py`): marker poses from corner
reprojection, block poses from the sticker geometry, tower yaw / layer lattice / slots from the poses, a joint
bundle adjustment of every block and a shared hand-eye correction, detection of blocks that moved during the scan,
physical constraints (blocks on the table-anchored lattice, no overlaps) and a MuJoCo twin that must stand still
under gravity. Several datasets can be merged (`reconstruct_tower.py scan-a scan-b --output merged`), and `--fix-globals <file>` re-uses the hand-eye correction, sticker size (19.04 mm on this setup), block length and layer pitch of an earlier fit (`camera/calibration/reconstruction_globals.json`), so scans of the same setup are consistent with each other. `reconstruction/report.md` lists the checks that need no ground truth; the simulated shuffled-tower
tests (`tests/test_reconstruct.py`) check accuracy against the truth.
