# Tower reconstruction

Tower yaw 131.81 deg, centre (599.1, -8.0) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.04 mm, std 1.27 mm, max 4.12 mm (49 blocks)
* reprojection error per block (px): median 1.41, max 3.96
* height residual to the 30 mm layer lattice: 1.12 mm rms; max tilt 2.41 deg
* neighbour gap inside layers: {'mean': 1.3458057794567504, 'std': 2.309064228371845, 'min': -6.203520233509237}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.31 mm, 90th percentile 3.25 mm, yaw median 0.67 deg (54 blocks); blocks differing by more than 5 mm: [4, 51]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 49, 'medium': 5, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 152.75 mm
* hand-eye correction found by the joint fit: [1.56, -1.92, -6.78] mm, 0.88 deg
* layer height from the fit: 31.13 mm; lattice offset from the table: +2.38 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.42 / max 5.39 mm, 30 blocks pushed apart by up to 3.23 mm
* twin fidelity: of 590 real marker detections (all views) the twin shows the same ID in the same place for 94.2 % (wrong ID there: 0, not found: 34), median centre shift 5.6 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.06 deg -> stable.
