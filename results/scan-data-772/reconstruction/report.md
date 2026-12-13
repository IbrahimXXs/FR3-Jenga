# Tower reconstruction

Tower yaw 130.21 deg, centre (592.5, -9.0) mm in the robot base frame.
44/54 blocks reconstructed; missing: [11, 16, 22, 27, 29, 31, 35, 42, 47, 52].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.24 mm, std 1.16 mm, max 3.71 mm (37 blocks)
* reprojection error per block (px): median 1.31, max 3.67
* height residual to the 30 mm layer lattice: 1.30 mm rms; max tilt 2.61 deg
* neighbour gap inside layers: {'mean': 14.45311318585851, 'std': 21.19427307112957, 'min': -3.1219616961235124}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.80 mm, 90th percentile 2.81 mm, yaw median 0.57 deg (44 blocks); blocks differing by more than 5 mm: [3, 50]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 37, 'medium': 7, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.948); block length 152.55 mm
* hand-eye correction found by the joint fit: [1.97, -1.91, -6.46] mm, 0.52 deg

## Blocks that moved during the scan

Their observations from earlier views disagreed with later ones (a block was bumped or false detections); each is reconstructed from its latest consistent views only:

* sticker block 38 (ids 76, 77): fits from view 22 on (4 -> 0.5 px rms), ignored views [18, 19, 20, 21]
* sticker block 49 (ids 98, 99): fits from view 21 on (4 -> 2.8 px rms), ignored views [13, 15, 18, 19, 20]
* sticker block 50 (ids 100, 101): fits from view 22 on (5 -> 0.6 px rms), ignored views [13, 15, 19, 20, 21]
* layer height from the fit: 31.07 mm; lattice offset from the table: +2.66 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.58 / max 6.14 mm, 17 blocks pushed apart by up to 2.27 mm
* twin fidelity: of 469 real marker detections (all views) the twin shows the same ID in the same place for 89.6 % (wrong ID there: 0, not found: 49), median centre shift 5.9 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 23.21 mm, max rotation 17.94 deg -> NOT stable (worst: block_17_0).
