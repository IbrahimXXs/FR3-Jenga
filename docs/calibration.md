# Calibrating the digital twin against the real tower

Code: [`src/fr_jenga/calibration.py`](../src/fr_jenga/calibration.py). Scripts: `scripts/calibration_*.py`.

## What is compared

The twin is built from a reconstruction (`tower_state.json`, measured block poses, projected so that no blocks overlap) with the
**measured mass of every block** (`results/calibration/block_masses.csv`: columns `block`, `mass_g`; block = sticker pair number,
stickers `2n` and `2n+1`; template in `block_masses_template.csv`). A real push is **replayed kinematically**: the rod tip follows
the path computed from the logged joint angles (own Franka forward kinematics, rod tip 323.4 mm from the flange), so the arm's
tracking lag and compliance are part of the input. The twin has to predict what the rod did not dictate:

| Observable | Real | Twin | Notes |
| --- | --- | --- | --- |
| contact force along the push | `O_F_ext_hat_K` projected on the push direction, minus the moving-friction bias from the free-air part of the same stroke | summed rod contact force | informative where the load is large (low layers); resolution about 0.2-0.5 N |
| displacement of the pushed block, its neighbours and the blocks above | same-pose before/after marker positions (plane-fit centre of each sticker, 25 frames) from the standoff view | block poses after settling | the hand-eye error cancels because the robot pose is identical before and after |
| final tower state | reconstruction after the push | final poses | collapse and drag |

The pushed block follows the rod, so its own displacement carries no friction information; the force and the response of the
other blocks do.

## Parameters

Block-block, block-table and rod-block friction; contact stiffness (`solref`), `impratio`, `condim`; per-block geometry
tolerance as nuisance parameters. Masses are measured, not fitted. Fitting: CMA-ES on residuals divided by their measurement noise,
then an ensemble around the optimum for a posterior; model structure chosen by held-out error (whole blocks and layers left out).

## Speed

A full 54-block replay costs about 7 ms per step. `PushSim(..., freeze_below=k)` welds the layers below `k` to the world (they only
carry load) and `PushSpec.trimmed(skip)` drops the free-air part: 0.8 ms per step, a push replay takes seconds.

## First result (2026-10-27, one push, nominal 0.16 kg for all blocks)

Push of block 45 (layer 14, 25 mm at 4 mm/s, `results/push/91_push_114715.csv`): the contact force is 0.38 N (sigma 0.21 N) above
the 2.5 N moving-friction bias. With every other parameter nominal the twin needs a block-block friction of **0.033
(1-sigma 0.015-0.05)**, about ten times below the nominal 0.4, and then predicts almost no drag of the blocks above (1-2 mm).
This is a single measurement at the edge of the force resolution (a layer-14 block carries only about 5 N from above), so it is
a hypothesis to test, not a result: a tilting-plane test of two blocks gives a direct prior, and pushes in lower layers (more load,
force 3-10 times larger) separate real low friction from a blind force estimate.
`scripts/calibration_first_estimate.py` repeats this with the measured masses once `block_masses.csv` exists.

## Real pushes (2026-10-27, tower rebuilt and re-scanned: `results/scan-data-3`)

`franka/21_calibrate.py` runs a push (30 mm free air, then 20 mm, 4 mm/s), with 12 RGB-D frames before and after from the same
standoff pose. `scripts/calibration_analyze_run.py` gives the arm's moving-friction bias (free-air part of the same stroke), the
contact force and the displacement of every marker seen in both image sets (frame noise 0.3-0.5 mm). `scripts/calibration_summary.py`
prints the table; `scripts/calibration_replay_run.py` replays a run in the twin.

| layer | slot (marker) | contact force N | note |
| --- | --- | --- | --- |
| 14 | 2 (91) | -0.07 | carries no load |
| 11 | 1 (69) | 9.5 | forces ramp to 13 N at the end |
| 11 | 0 (67) | 3.9 | |
| 11 | 2 (70) | about 4 | bias estimate corrupted; rod tip 15 mm out of place (tool turned in the hand) |
| 9 | 2 (55) | 0.9 | |
| 9 | 1 (56) | 11.4 | |
| 9 | 0 (58) | 0.6 | |

Findings:
* The weight above a layer rests very unevenly on its three blocks (in layer 9, one block carries almost all of it). Pushability is
  decided by tenths of a millimetre of thickness. The first friction estimate (0.03, from block 45) came from a block that carried
  no load and is wrong.
* The sum of the three forces of a layer gives friction without knowing the split: `sum F = mu (2 W + 3 m g)` with W the weight
  above the layer. Layer 11: mu about 0.30; layer 9: about 0.17. The two disagree, so a plain Coulomb sum is not the whole story
  (load-dependent friction, the blocks above sliding with the pushed block, or stick-slip).
* The twin with the weight spread evenly predicts 10.3 N for marker 69 (real 9.5 N) but 2.5-4.9 N for marker 91 (real 0) and drags the
  other blocks by about 8 mm (real 1-2 mm). The twin needs per-block thickness (load share) as parameters.
* The tool turns in the 20 N grasp under a loaded push (rod tip up to 15 mm out of place; this broke the insertion). The grasp
  force is 40 N now and the runner checks the rod tip pixel before every push.

## Push, observe, update (second tower, scan-data-4 to scan-data-5)

One block per cycle (`scripts/calibration_cycle.py`: push, analyse, update the state from the markers that moved), full re-scan
when the local update is not enough. Results, 20 mm pushes at 4 mm/s:

| layer | block (marker) | contact force N | what moved |
| --- | --- | --- | --- |
| 14 | middle (93) | 5.25 | layer-16 blocks 8-9 mm along the push, neighbours 1-2 mm |
| 14 | side (91) | 0.06 | nothing |
| 14 | side (94) | 0.24 | nothing |
| 13 | middle (80) | 8.5 | **layers 13-17 turned as one stack by 6.7 degrees**, 9 mm sideways, up to 27 mm along the push |

* Taking the middle block as the one that carries the weight above its layer, the friction is `F / (2 W + m g)`: layer 14 0.18,
  layer 13 0.22, layer 11 0.17, layer 9 0.15 (W from 155 g blocks). The layer sums (all three blocks) give 0.17 (layer 14) and 0.17
  (layer 9). **Kinetic block-block friction is about 0.17 (+-0.03)**, not the 0.4 the twin used.
* In every layer measured the middle block carries almost all the weight above it, the two side blocks next to nothing.
* The twin with the weight spread evenly gives 2-3 N for the middle blocks (real 5-8.5 N) and about 2 N for side blocks (real 0.1-0.2 N).
  With the side blocks 0.2 mm thinner (`scene_from_state(..., thickness=...)`) it matches the side blocks (0.22 and 0.23 N) and the motion of
  their neighbours (0.3 mm); the middle block's force stays near 2.6 N whatever the thickness (the twin's layer above rocks and loads
  the sides), and the collective turn of the upper stack (6.7 degrees) is not reproduced (the twin moves them 3-4 mm, no rotation).
* A local marker update cannot follow a rotation of a stack: a full re-scan is needed after a push that moves the layers above.
  After the layer-13 push the stack of layers 13-17 has moved up to 27 mm and turned 6.7 degrees: deeper pushes risk the tower.

## Deeper layers with half-size first pushes (same tower, scan-data-5 to scan-data-6)

| layer | block (marker), push | contact force N | what moved |
| --- | --- | --- | --- |
| 12 | middle (74), 10 mm | 7.0 | nothing above, neighbours under 1 mm |
| 12 | side (76), 20 mm | 1.6 | nothing |
| 12 | side (72), 20 mm | 0.2 | nothing |
| 10 | middle (60), 10 mm | 10.7 | neighbours and layer 12 about 1-2 mm |
| 10 | side (64), 20 mm | 0.8 | nothing |
| 10 | side (63), 20 mm | 3.1 | |
| 8 | middle (50), 10 mm | 0.5 | nothing: the weight is not on the middle block here |
| 8 | side (52), 10 mm | 9.2 | all visible markers from layer 8 up 3.7 mm sideways, layer 10 by 5-6 mm |

* Layer sums over a layer's three blocks give friction `sum F / (2 W + 3 m g)`: layer 14 0.17, layer 12 0.175, layer 10 0.21, layer 9 0.17
  (the layer-11 value of 0.30 came from a disturbed tower and a turned tool). **Kinetic block-block friction about 0.18 (+-0.03).**
* In layers 14 to 9 the middle block carries the weight above it; in layer 8 it is a side block (its middle block gave 0.5 N).
* Re-scan after the layer-8 push (scan-data-6): the tower yaw estimate went 133.2 (scan 4), 131.1 (scan 5), 128.6 degrees (scan 6).
  Every block from layer 2 up has turned by about 2.5 degrees since scan 5 and moved 1-4 mm, layers 0-1 did not move: the
  tower body is twisting about the layer 1/2 interface, pushes off the tower axis (side blocks) add torque. The tower still
  passes the settle test, but it is not safe to push deeper without rebuilding it.

## Unattended run (re-straightened tower, scan-data-9 to scan-data-14)

| layer | blocks (marker, push mm): contact force N | sum N | mu from the sum rule |
| --- | --- | --- | --- |
| 14 | 93 (20): 5.3, 91 (20): 0.1, 94 (20): 0.2 | 5.6 | 0.17 |
| 13 | 80 (10): 7.1, 78 (20): 3.6, 82 (20): 3.3 | 13.9 | 0.34 |
| 12 | 74 (10): 7.0, 76 (20): 1.6, 72 (20): 0.2 | 8.8 | 0.175 |
| 10 | 60 (10): 10.7, 64 (20): 0.8, 63 (20): 3.1 | 14.7 | 0.21 |
| 8 | 50 (10): 0.5, 52 (10): 9.2, 49 (20): 10.5 | 20.2 | 0.23 |
| 7 | 45 (10): 1.3, 42 (10): 11.5, 47 (20): 11.2 | 24.0 | 0.25 |
| 6 | 36 (10): 2.3 (38 and 41: no straight stroke in this tower) | | |

* The layer sums scatter from 0.17 to 0.34 (mean about 0.22): the sum rule is not a clean Coulomb sum. Pushes after the first in a layer
  find the weight already shifted onto the sides (layer 13: the sides carried 3.5 N each once the middle block had moved), and 10 mm
  pushes may not have reached their plateau. **Friction 0.2 +- 0.06**; a proper value needs the twin fit with the push order and states.
* The tower body twists on its base with every off-axis push: scan 9 straight (-1.5 degrees of top-vs-base twist), after the layer-7 push of block 42
  -6.9, after block 47 +3.5 (a +10 degree swing of everything above layer 2). The sign of the twist follows the torque of the push about
  the tower axis (`r x d` of the pushed face), checked on blocks 42 (-) and 47 (+); the driver now picks the side that turns the tower back.
* Failure on the way: after the layer-6 push the tool was released without being seated (the rod tip could not be found in the image,
  so no compensation) and lies on the table. `step4_return` now lets go only after a force stop on the socket floor with the TCP at
  221-229 mm; otherwise it raises and keeps holding.

## Camera and USB

The D405 shares an xHCI controller with the keyboard, mouse, Wi-Fi and USB Ethernet. A stream restart or `hardware_reset()`
while streaming crashed that controller (2026-10-27). The camera code no longer restarts the stream; a stalled stream raises an
error. The camera still drops off the bus now and then (cable strain): re-plug it and check `lsusb -t | grep uvc` shows 5000M.

## Next

1. Thickness (and mass) of each block with calipers, so the twin gets the right load shares; or fit a thickness offset per block.
2. Pushes in more layers (layers 14, 8, 5, 3 triples) to test the sum rule and the load dependence of friction.
3. A tilting-plane friction test as an independent prior.
4. Fit: CMA-ES over friction, contact stiffness and per-block thickness offsets against force and marker displacements.


## Fixed tool placement (2026-10-28)

The tool was dropped twice (turned in the grasp; released unseated). Cause of the second: the grasp was aimed at the live marker-200
reading (raw hand-eye: x 295-300, y 374-378 mm) while the return line sits at the stored socket (294.0, 375.7 mm), so the tool hung up to
6 mm off its own socket and missed it. Now the socket is treated as fixed: grasp and return use the stored socket position and the same
vertical line, marker 200 only checks that the tool stands there (+-8 mm against `results/tool-view/socket_marker_reference.json`) and gives
the handle yaw. Gripper timing: the fingers open only within 6 mm of the socket axis below 235 mm TCP height; the release needs an insertion
that stopped on the socket floor (TCP z 221-229 mm, xy within 4 mm), with one lift-and-retry; the closing width must be 27-37 mm and must
not change during the lift; the fingers are verified open before the lift-off. `--return-tool` does nothing if the fingers are open (empty
hand); `--check-tool` and the driver's `--wait-tool-minutes` wait for the tool to stand in its socket. The driver retries a failed cycle once
(after putting the tool back) and stops on the second failure in a row or when the tool cannot be put back.

## Unattended session of 2026-10-28 (layers 5, 4, 3, 1, 15, 16)

User scope: skip the first, the second and the last floor (layers 0, 1, 17). Contact force along the push after removing the moving-friction bias:

| layer | block (slot) | push | force |
|---|---|---|---|
| 5 | 16 (mid) | 10 mm | 0.99 N |
| 5 | 15 | 10 mm | 11.67 N |
| 5 | 17 | 20 mm | 12.53 N |
| 3 | 9 | 10 mm | 7.95 N |
| 3 | 11 | 10 mm | 0.94 N |
| 3 | 10 (mid) | aborted | above 20 N after about 4 mm (robot reflex) |
| 15 | 46 (mid) | 10 mm | 4.52 N |
| 15 | 45 | 20 mm | 0.55 N |
| 15 | 47 | 20 mm | 0.60 N |
| 16 | 49 (mid) | 10 mm | 1.80 N |
| 16 | 48 | 10 mm | 1.09 N |
| 16 | 50 | 10 mm | 0.41 N |
| 1 | 4 (mid) | 10 mm | 0.58 N (raw data lost by a wrong rm, force kept in the log) |

- Layers 2 and 4 admit no straight stroke on any face (twin check, also with 0.03 m padding: arm kinematics, not padding); layers 1, 3, 5, 6
  (39, 41) and above do. The load-carrying block sits in the middle in layers 3 and 15, on the side in layer 5.
- Layer 3's middle block exceeds the 20 N the robot's cartesian reflex allows; the push force limit is now 17 N and the driver backs the
  rod out (`--retreat marker:push_mm`, along the planned stroke line), skips the block and re-scans.
- Tower after the session: twist -4.6 deg, worst tilt 2.4 deg, 54 blocks, worst unpushed block moved 7.4 mm.

Causes of the tool drops and the transient failures (all fixed, see the commits of 2026-10-28):
1. A timing reflex (`communication_constraints_violation`, velocity/acceleration discontinuity; the machine is shared and loaded) stopped the
   move to above the socket after a push. `step4_return` raised, but `calibration_cycle.py` ignored the exit code and reported success, so the
   driver never put the tool back and the next cycle's first action, opening the fingers, dropped it. Now: the cycle prints
   `TOOL-RETURN-FAILED`, the driver returns the tool, `arm_open` refuses to open over something handle-sized, and free-space moves plan again
   from where a timing reflex stopped them (up to 2 times).
2. A scan aborted twice at the same leg (view 5 -> 6) by the same kind of reflex: the driver repeats a scan up to 3 times, going back above the
   socket first.
3. `gripper_log.txt` records finger width and TCP at grasp, lift, seat, release and lift-off for every pick-up and return.

## CMA-ES fit of 2026-10-28 (today's pushes only; `scripts/calibration_fit_cma.py`, results in results/calibration/fit/fit_firstpass)

Data: 38 pushes of one tower build (layers 16 to 8, 5, 3; second-round pushes from layer 16 down to 8 after the first pass). Parameters: block-block
friction, rod-block friction, contact time constant (solref), impratio, and per layer the thickness deficits of its three blocks (0 to 1.5 mm,
prior 0.5 mm) that set which block carries the load. Protocol: train on the first push of every block (31 runs), validate on the later pushes of
the same blocks (7 runs). 30 generations, population 14.

| | force error rms | displacement rms |
|---|---|---|
| start parameters, train | 3.53 N (mean real 4.41 N) | 1.93 mm |
| fitted, train | 2.19 N | 1.62 mm |
| start parameters, validation | 1.85 N (mean real 2.81 N) | 1.42 mm |
| fitted, validation | 0.64 N | 0.88 mm |

Fitted: block-block friction 0.41, rod-block friction 0.13, solref 6.4 ms, impratio 18.6 (near the upper bound 30). Caveats: the validation runs are
few and mostly low-force blocks; the train error is still half the mean force; rod and block friction traded off against each other during the
search (0.56/0.31 and 0.07/0.43 had similar loss), so they are not separately identified; 0.41 is above the 0.2 +- 0.06 of the layer-sum rule.
Twin and real forces correlate (r = 0.93 over all runs) and the means agree (4.6 vs 4.1 N); the worst misses are the load-carrying block
(twin 15.8 N vs real 7.95 N for block 9; 0.6 vs 5.4 N for block 27): which block carries the load is what the thickness deficits are meant to
capture and they are the weak part.

The collection stopped after layer 8's second round: the 20 mm push of block 26 (10.2 N) tipped the top-layer block 53 (roll 32 deg), which
broke the reconstruction export (layer 18) and would break the twin's flat-block assumption. Layers 7, 6, 5 and 3 for the second round are left.

## Second tower build, session of 2026-10-29 (layers 16 to 6, one push per block)

The tower was fully repositioned before this session, so it is a new build (scan-data-36 onwards); the per-layer load carrier is not the same as on
10-28. Push sizes: 10 mm for the first block of a layer, 15 mm once a carrier has been found in that layer (20 mm shook the loose top block off
yesterday). Contact force along the push (N), slot 0 / 1 / 2 as in the state files:

| layer | slot 0 | slot 1 (middle) | slot 2 |
|---|---|---|---|
| 16 | b50 0.42 | b49 1.36 | b48 1.10 |
| 15 | b45 0.54 | b46 4.72 | b47 0.93 |
| 14 | b44 2.99 | b43 4.33 | b42 0.43 |
| 13 | b39 3.89 | b40 7.58 | b41 0.94 |
| 12 | b38 3.31 | b37 8.64 | b36 0.35 |
| 11 | b33 5.30 | b34 10.67 | b35 1.09 |
| 10 | b32 8.80 | b31 0.87 | b30 7.14 |
| 9 | b27 6.22 | b28 13.06 | b29 1.37 |
| 8 | b26 11.02 | b25 0.57 | b24 10.55 |
| 7 | b21 12.25 | b22 1.05 | b23 9.38 |
| 6 | b20 12.28 | b19 stopped at 17 N (too heavy) | b18 no straight stroke from that side |

Collection ended when the tower body had turned to -21 deg against its base (the limit was 14 deg, raised to 18 deg during the session; every
heavy push on layers 8 to 6 turned it by about 3 deg and the corrective-first side order could no longer undo that). Tilt stayed at 2.3 deg and all
54 blocks stayed in place. Layers 5 and 3 were not pushed in this build.

Problems and what was changed (all in the code now):
1. **Camera.** The D405 hangs behind a USB hub; the kernel log shows that hub dropping and re-enumerating ("device not accepting address, error
   -71") whenever the cable is moved by the arm. Four camera dropouts in the session, once with the tool in the gripper and the rod at a block.
   After a re-enumeration the first camera start delivers no frame: `camera/hardware.py` now stops and starts the pipeline again (at most twice,
   never a hardware reset, and a stream that stalls while running still raises). The link also fell to 480M once; the pipeline works at 480M
   but slower. Advice: plug the camera into a USB 3 port of the PC itself, not into the hub, and fix the cable with slack.
2. **Timing reflexes** in scans (views 4 to 8, 17, 23) at load averages of 6 to 13 (another user's training jobs on the machine); a scan is repeated up
   to 3 times, 1 of 2 attempts fails on a loaded machine. Not fixed, only retried.
3. **`--go-pre` could not start** when a reflex had stopped the arm 24.7 mm from the tool stand (clearance 25 mm): it now retries once with a
   12 mm clearance. `plan` errors now say what the start and goal collide with and print the start joint angles.
4. **Retreat after a force-limit stop** (block 19, layer 6, 17.3 N): the re-planned stroke differed from the executed one by 0.022 rad, so
   `--retreat` refused to move. New `--retreat-log push.csv` backs out along the logged joint path in reverse (same motion, collision free by
   construction), and `--retreat` now falls back to a straight line built by IK from the real joint angles (mismatch faded out over 50 mm) when no
   planned sample is within 0.01 rad. Tested offline in dry-run first; the tool went back into its socket without help.
5. The fit script keeps one set of thickness deficits per tower build and layer (key `YYYYMMDD:layer`), and has a `--protocol holdout`
   (every fourth run of a build is kept out of the fit).

## CMA-ES fits on both tower builds (2026-10-28 and 2026-10-29; 69 pushes, held-out protocol)

Data: 38 pushes of the 10-28 build and 31 of the 10-29 build (layers 3 to 16). Held-out protocol (`--protocol holdout`): every fourth push of a
build, in time order, is kept out of the fit (16 runs); the other 53 train. Each build and layer has its own thickness deficits (they describe
how that particular tower is stacked). Force error is the rms of (twin - real) contact force along the push, displacement is the rms over the
tracked blocks.

| fit | parameters | train force | train disp. | held-out force | held-out disp. | held-out corr. |
|---|---|---|---|---|---|---|
| start values (mu 0.2/0.3, solref 5 ms, impratio 3) | 0 | 3.34 N | 1.89 mm | 3.27 N | 1.71 mm | 0.44 |
| 4 global parameters only (`fit_globals_only`) | 4 | 4.09 N | 1.87 mm | 3.68 N | 1.54 mm | - |
| globals + deficits, 22 build-layers (`fit_holdout_1029b`, diagonal CMA, forces-informed start, 40 gens) | 70 | 1.03 N (r 0.98) | 1.80 mm | 3.45 N | 2.30 mm | 0.59 |

Mean real force: 4.62 N (train), 4.06 N (held out).

Reading:
1. The deficits fit the training runs well (1.03 N, r 0.98) but do not predict the held-out blocks (3.45 N, no better than the start values).
   70 parameters for 53 runs, and a deficit describes one block's place in one stack: it can only be learnt from a push of that block. The
   10-28 fit that validated on later pushes of the SAME blocks in the same build (0.64 N, `fit_firstpass`) is consistent with this. The
   deficits are a description of a particular tower, not a transferable material parameter.
2. Where the twin gets the load carrier right the prediction is good (e.g. b34 10.67 N real, 10.11 fitted; b28 13.06; b27 7.14 vs 7.72;
   b37 9.16 vs 7.88); where it gets it wrong it is badly wrong (b45: 1.05 real, 10.89 fitted; b22: 1.37 vs 7.86; b9 7.95 vs 1.69).
3. The four global parameters hardly constrain anything on their own (loss 26.0 to 22.1; the fitted force rms is even larger than at the
   start values) and they are NOT identified separately: block friction / rod friction came out 0.41/0.13, 0.36/0.08 and 0.12/0.40 in the three
   fits, i.e. a trade-off (the force depends on a combination). Do not quote these as measured friction coefficients. The layer-sum rule
   (mu 0.2 +- 0.06) remains the only independent value.
4. The next experiment that can test the deficits is a repeat round of pushes of the same blocks in one build, from the other side or after
   a rescan; for the friction pair a measurement that separates the two (e.g. the tilt angle at which a block slides, or pushing a block that
   carries no load) is needed.


## Per-block fit (one parameter set per block position, both tower builds)

The tower is rebuilt in the same order each time, so the block at a given layer and slot is the same physical block and carries the same share of
the load. The 10-28 and 10-29 forces agree closely at nearly every position (block 10: 9.5 / 0.8 / 6.0 N, then 8.8 / 0.9 / 7.1 N). The fit therefore
keys the thickness deficits by layer position (`--key position`), shared by both builds, instead of by build as before (`--key build`).

Held-out test (`--protocol repeat-holdout`: every third push of a block that was pushed at least twice is held out, at least one push of that block
always trains; 58 training, 11 held-out pushes, 43 parameters, diagonal CMA-ES, 30 generations):

| | start values | fitted |
|---|---|---|
| held-out force error (mean real force 4.82 N) | 3.80 N | 0.83 N |
| held-out displacement error | 0.66 mm | 2.17 mm |
| training force error | 3.22 N | 1.44 N |

Forces carry over to pushes the fit never saw; displacements do not. On heavy pushes the fitted twin moves the block 3 to 5 mm too far (worse than the
start values on 9 of the 11 held-out pushes), whereas the start values predict almost no motion, which matches the small real motions. The 11 held-out
pushes are all from 10-28 and mostly layers 8 to 16.

Final fit on all 69 pushes (`results/calibration/fit/fit_position_all`): mu_block 0.41, mu_tool 0.10, solref 9.9 ms, impratio 17.8 (it touched the upper
bound 30 during the run); training force error 1.30 N, displacement 1.72 mm (start values 3.32 N, 1.85 mm). The friction pair is still not identified separately
(the earlier fits gave 0.41/0.13, 0.36/0.08, 0.12/0.40); the pair is a fitted value, not a measurement. Positions pushed once or twice (layers 3 to 7) are close to
the prior; layer 3 slot 0 is badly predicted (7.95 N real, 3.10 N twin). The deficit is relative to the thickest block of the layer.

Mean over the pushes of each position (training data, so these are fit values, not predictions):

| layer | slot | pushes | thickness deficit (mm) | real force (N) | twin force (N) |
|---|---|---|---|---|---|
| 16 | 2 | 3 | 0.30 | 1.03 | 0.61 |
| 16 | 1 | 3 | 0.00 | 1.49 | 2.01 |
| 16 | 0 | 3 | 0.53 | 0.36 | 0.59 |
| 15 | 2 | 3 | 1.09 | 0.75 | 0.56 |
| 15 | 1 | 3 | 0.00 | 4.23 | 4.21 |
| 15 | 0 | 3 | 0.82 | 0.53 | 0.55 |
| 14 | 2 | 2 | 1.21 | 0.35 | 0.54 |
| 14 | 1 | 2 | 0.09 | 4.06 | 5.42 |
| 14 | 0 | 2 | 0.00 | 3.27 | 4.56 |
| 13 | 2 | 2 | 0.76 | 1.13 | 0.60 |
| 13 | 1 | 2 | 0.00 | 7.28 | 7.42 |
| 13 | 0 | 2 | 0.14 | 4.16 | 4.56 |
| 12 | 2 | 2 | 0.64 | 0.38 | 0.51 |
| 12 | 1 | 2 | 0.00 | 8.90 | 9.31 |
| 12 | 0 | 2 | 0.06 | 5.03 | 6.60 |
| 11 | 2 | 2 | 0.74 | 1.16 | 0.55 |
| 11 | 1 | 2 | 0.00 | 9.92 | 10.53 |
| 11 | 0 | 2 | 0.48 | 5.38 | 4.01 |
| 10 | 2 | 2 | 0.00 | 6.59 | 7.44 |
| 10 | 1 | 2 | 1.20 | 0.83 | 0.45 |
| 10 | 0 | 2 | 0.65 | 9.13 | 8.89 |
| 9 | 2 | 2 | 1.25 | 0.98 | 0.57 |
| 9 | 1 | 2 | 0.00 | 12.21 | 13.55 |
| 9 | 0 | 2 | 0.42 | 5.81 | 6.61 |
| 8 | 2 | 2 | 0.00 | 9.90 | 11.27 |
| 8 | 1 | 2 | 0.94 | 0.63 | 0.44 |
| 8 | 0 | 2 | 0.39 | 10.63 | 13.91 |
| 7 | 2 | 1 | 0.60 | 9.38 | 8.64 |
| 7 | 1 | 1 | 0.75 | 1.05 | 0.76 |
| 7 | 0 | 1 | 0.00 | 12.25 | 15.04 |
| 6 | 0 | 1 | 0.00 | 12.28 | 11.42 |
| 5 | 1 | 1 | 0.61 | 0.99 | 0.55 |
| 5 | 0 | 2 | 0.17 | 12.10 | 14.42 |
| 3 | 2 | 1 | 0.70 | 0.94 | 1.99 |
| 3 | 0 | 1 | 0.47 | 7.95 | 3.10 |
