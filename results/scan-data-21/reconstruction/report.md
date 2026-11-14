# Tower reconstruction

Tower yaw 132.19 deg, centre (592.1, -7.0) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.03 mm, std 1.01 mm, max 2.66 mm (53 blocks)
* reprojection error per block (px): median 1.51, max 3.79
* height residual to the 30 mm layer lattice: 0.92 mm rms; max tilt 2.38 deg
* neighbour gap inside layers: {'mean': 1.27294941613481, 'std': 1.8342327657488553, 'min': -3.484696537178304}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.31 mm, 90th percentile 2.35 mm, yaw median 0.69 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.949); block length 152.62 mm
* hand-eye correction found by the joint fit: [1.59, -1.99, -6.7] mm, 0.89 deg
* layer height from the fit: 31.15 mm; lattice offset from the table: +2.29 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.31 / max 4.24 mm, 32 blocks pushed apart by up to 4.20 mm
* twin fidelity: of 661 real marker detections (all views) the twin shows the same ID in the same place for 94.7 % (wrong ID there: 0, not found: 35), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.03 deg -> stable.
