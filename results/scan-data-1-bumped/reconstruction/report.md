# Tower reconstruction

Tower yaw 129.30 deg, centre (587.1, -4.4) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.63 mm, std 1.46 mm, max 5.48 mm (51 blocks)
* reprojection error per block (px): median 1.09, max 2.86
* height residual to the 30 mm layer lattice: 1.04 mm rms; max tilt 2.20 deg
* neighbour gap inside layers: {'mean': 1.3478934399847333, 'std': 1.9356603033095134, 'min': -3.3066570498960086}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.02 mm, 90th percentile 2.78 mm, yaw median 0.27 deg (54 blocks); blocks differing by more than 5 mm: [0, 6]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 51, 'medium': 3, 'low': 0}
* printed sticker size from the fit: 19.05 mm (assumed 20.0 mm, scale 0.953); block length 152.51 mm
* hand-eye correction found by the joint fit: [1.21, -2.45, -6.39] mm, 0.74 deg

## Blocks that moved during the scan

Their observations from earlier views disagreed with later ones (a block was bumped or false detections); each is reconstructed from its latest consistent views only:

* sticker block 50 (ids 100, 101): fits from view 20 on (87 -> 0.2 px rms), ignored views [3, 4, 5]
* sticker block 51 (ids 102, 103): fits from view 20 on (123 -> 0.2 px rms), ignored views [3, 4, 5, 6]
* sticker block 53 (ids 106, 107): fits from view 20 on (31 -> 0.2 px rms), ignored views [3, 4, 5, 6]
* layer height from the fit: 31.12 mm; lattice offset from the table: +3.42 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 3.40 / max 5.94 mm, 38 blocks pushed apart by up to 3.19 mm
* twin fidelity: of 494 real marker detections (all views) the twin shows the same ID in the same place for 90.7 % (wrong ID there: 11, not found: 35), median centre shift 9.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.04 deg -> stable.
