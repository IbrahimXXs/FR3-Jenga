# Tower reconstruction

Tower yaw 132.45 deg, centre (592.7, -7.6) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.07 mm, std 1.12 mm, max 2.85 mm (53 blocks)
* reprojection error per block (px): median 1.48, max 3.69
* height residual to the 30 mm layer lattice: 0.94 mm rms; max tilt 2.29 deg
* neighbour gap inside layers: {'mean': 1.3284167957662687, 'std': 1.8292296331574756, 'min': -3.4935375218533293}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.18 mm, 90th percentile 2.21 mm, yaw median 0.72 deg (54 blocks); blocks differing by more than 5 mm: [6]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.949); block length 152.60 mm
* hand-eye correction found by the joint fit: [1.6, -1.95, -6.77] mm, 0.88 deg
* layer height from the fit: 31.15 mm; lattice offset from the table: +2.26 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.31 / max 4.25 mm, 28 blocks pushed apart by up to 4.18 mm
* twin fidelity: of 653 real marker detections (all views) the twin shows the same ID in the same place for 96.0 % (wrong ID there: 0, not found: 26), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.02 deg -> stable.
