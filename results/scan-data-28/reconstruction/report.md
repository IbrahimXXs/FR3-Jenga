# Tower reconstruction

Tower yaw 131.70 deg, centre (598.4, -8.3) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.10 mm, std 1.19 mm, max 3.04 mm (51 blocks)
* reprojection error per block (px): median 1.37, max 3.90
* height residual to the 30 mm layer lattice: 1.08 mm rms; max tilt 2.41 deg
* neighbour gap inside layers: {'mean': 1.5122120428496346, 'std': 2.4150861785852777, 'min': -6.472340903774208}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.12 mm, 90th percentile 2.68 mm, yaw median 0.63 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 51, 'medium': 3, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 152.71 mm
* hand-eye correction found by the joint fit: [1.51, -1.9, -6.8] mm, 0.88 deg
* layer height from the fit: 31.13 mm; lattice offset from the table: +2.42 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.54 / max 5.27 mm, 29 blocks pushed apart by up to 3.53 mm
* twin fidelity: of 612 real marker detections (all views) the twin shows the same ID in the same place for 94.8 % (wrong ID there: 0, not found: 32), median centre shift 5.6 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.05 deg -> stable.
