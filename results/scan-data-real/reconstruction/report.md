# Tower reconstruction

Tower yaw 129.16 deg, centre (587.0, -4.4) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.00 mm, std 1.83 mm, max 8.12 mm (51 blocks)
* reprojection error per block (px): median 1.72, max 3.19
* height residual to the 30 mm layer lattice: 1.00 mm rms; max tilt 2.09 deg
* neighbour gap inside layers: {'mean': 1.445967549655348, 'std': 1.8489171578833228, 'min': -3.51458195139194}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.93 mm, 90th percentile 2.11 mm, yaw median 0.35 deg (54 blocks); blocks differing by more than 5 mm: [0, 53]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 51, 'medium': 3, 'low': 0}
* hand-eye correction found by the joint fit: [1.38, -2.61, -6.42] mm, 0.75 deg

## Blocks that moved during the scan

Their observations from earlier views disagreed with later ones (a block was bumped or false detections); each is reconstructed from its latest consistent views only:

* sticker block 50 (ids 100, 101): fits from view 20 on (88 -> 1.1 px rms), ignored views [3, 4, 5]
* sticker block 51 (ids 102, 103): fits from view 20 on (122 -> 1.3 px rms), ignored views [3, 4, 5, 6]
* sticker block 53 (ids 106, 107): fits from view 20 on (31 -> 1.6 px rms), ignored views [3, 4, 5, 6]
* layer height from the fit: 31.16 mm; lattice offset from the table: +2.97 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.91 / max 5.40 mm, 37 blocks pushed apart by up to 3.39 mm
* twin fidelity: of 494 real marker detections (all views) the twin shows the same ID in the same place for 90.9 % (wrong ID there: 11, not found: 34), median centre shift 8.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.04 deg -> stable.
