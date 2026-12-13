# Tower reconstruction

Tower yaw -44.95 deg, centre (377.2, -13.4) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.09 mm, std 1.40 mm, max 7.63 mm (53 blocks)
* reprojection error per block (px): median 1.27, max 2.31
* height residual to the 30 mm layer lattice: 1.10 mm rms; max tilt 2.08 deg
* neighbour gap inside layers: {'mean': 4.4818474228875, 'std': 12.376499886130562, 'min': -4.334195337376473}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.11 mm, 90th percentile 1.72 mm, yaw median 0.25 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 152.37 mm
* hand-eye correction found by the joint fit: [1.16, -1.49, -7.06] mm, 0.41 deg
* layer height from the fit: 31.06 mm; lattice offset from the table: +1.58 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.45 / max 4.07 mm, 26 blocks pushed apart by up to 4.13 mm
* twin fidelity: of 601 real marker detections (all views) the twin shows the same ID in the same place for 96.8 % (wrong ID there: 0, not found: 19), median centre shift 6.0 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 1.27 mm, max rotation 0.24 deg -> stable.
