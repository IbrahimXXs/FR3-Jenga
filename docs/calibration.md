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

## Experiments to run next (need a rebuilt tower: block 45 was pushed out)

1. Weigh the blocks (`block_masses.csv`), caliper about 10 blocks, tilting-plane friction test on 2-3 pairs, 10 repeats each.
2. Free-air passes at 4, 20 and 50 mm/s along the push line, to get the moving-friction bias of the arm per speed and direction.
3. Pushes of 15-25 mm in layers 14, 11, 8 and 5 (a load ladder), 4 mm/s, 3 replicates each, then the same in a second tower
   column; one speed series (4, 20, 50 mm/s) in one layer. Before and after every push: the same-pose marker measurement.
4. Hold out whole layers for validation; finish with one full push-out and compare the predicted drag of the upper blocks.
