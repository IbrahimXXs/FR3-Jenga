# Tower reconstruction

Tower yaw -44.57 deg, centre (377.6, -10.4) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.96 mm, std 2.36 mm, max 9.81 mm (50 blocks)
* reprojection error per block (px): median 1.30, max 2.92
* height residual to the 30 mm layer lattice: 0.85 mm rms; max tilt 1.89 deg
* neighbour gap inside layers: {'mean': 3.960184008726346, 'std': 10.23221160249278, 'min': -2.658378905292469}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.91 mm, 90th percentile 2.06 mm, yaw median 0.26 deg (53 blocks); blocks differing by more than 5 mm: [35]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 50, 'medium': 3, 'low': 1}
* printed sticker size from the fit: 19.03 mm (assumed 20.0 mm, scale 0.951); block length 152.71 mm
* hand-eye correction found by the joint fit: [1.5, -2.42, -7.44] mm, 0.56 deg

## Blocks that moved during the scan

Their observations from earlier views disagreed with later ones (a block was bumped or false detections); each is reconstructed from its latest consistent views only:

* sticker block 35 (ids 70, 71): fits from view 25 on (11 -> 0.0 px rms), ignored views [15, 16, 20]
* layer height from the fit: 31.09 mm; lattice offset from the table: +1.15 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.25 / max 3.04 mm, 28 blocks pushed apart by up to 1.86 mm
* twin fidelity: of 514 real marker detections (all views) the twin shows the same ID in the same place for 95.9 % (wrong ID there: 0, not found: 21), median centre shift 5.6 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.87 mm, max rotation 0.21 deg -> stable.
