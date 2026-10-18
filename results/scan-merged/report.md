# Tower reconstruction

Tower yaw 129.44 deg, centre (588.1, -4.0) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.90 mm, std 2.93 mm, max 15.74 mm (53 blocks)
* reprojection error per block (px): median 3.31, max 6.70
* height residual to the 30 mm layer lattice: 1.16 mm rms; max tilt 2.10 deg
* neighbour gap inside layers: {'mean': 1.1566714433930476, 'std': 1.829184446276745, 'min': -3.290670710959599}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.75 mm, 90th percentile 3.24 mm, yaw median 0.39 deg (54 blocks); blocks differing by more than 5 mm: [50]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 19.04 mm (assumed 20.0 mm, scale 0.952); block length 152.49 mm
* hand-eye correction found by the joint fit: [0.24, -1.5, -6.17] mm, 0.64 deg

## Blocks that moved during the scan

Their observations from earlier views disagreed with later ones (a block was bumped or false detections); each is reconstructed from its latest consistent views only:

* sticker block 50 (ids 100, 101): fits from view 32 on (72 -> 1.2 px rms), ignored views [3, 4, 5, 20, 21]
* sticker block 51 (ids 102, 103): fits from view 20 on (89 -> 3.6 px rms), ignored views [3, 4, 5, 6]
* sticker block 53 (ids 106, 107): fits from view 20 on (36 -> 4.8 px rms), ignored views [3, 4, 5, 6]
* layer height from the fit: 31.01 mm; lattice offset from the table: +4.77 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 4.60 / max 7.21 mm, 37 blocks pushed apart by up to 6.09 mm
* twin fidelity: of 984 real marker detections (all views) the twin shows the same ID in the same place for 86.9 % (wrong ID there: 9, not found: 120), median centre shift 12.4 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.04 deg -> stable.
