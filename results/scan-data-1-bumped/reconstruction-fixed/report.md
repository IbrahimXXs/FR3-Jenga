# Tower reconstruction

Tower yaw 129.13 deg, centre (586.5, -4.0) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +1.04 mm, std 2.13 mm, max 7.41 mm (51 blocks)
* reprojection error per block (px): median 1.23, max 3.53
* height residual to the 30 mm layer lattice: 1.00 mm rms; max tilt 2.18 deg
* neighbour gap inside layers: {'mean': 1.3026523899098614, 'std': 1.9946594470788954, 'min': -3.374634729882642}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.69 mm, 90th percentile 1.93 mm, yaw median 0.16 deg (54 blocks); blocks differing by more than 5 mm: [0, 6, 53]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 51, 'medium': 3, 'low': 0}
* printed sticker size from the fit: 19.04 mm (assumed 20.0 mm, scale 0.952); block length 152.49 mm
* hand-eye correction found by the joint fit: [0.24, -1.5, -6.17] mm, 0.64 deg

## Blocks that moved during the scan

Their observations from earlier views disagreed with later ones (a block was bumped or false detections); each is reconstructed from its latest consistent views only:

* sticker block 50 (ids 100, 101): fits from view 20 on (87 -> 0.3 px rms), ignored views [3, 4, 5]
* sticker block 51 (ids 102, 103): fits from view 20 on (123 -> 0.3 px rms), ignored views [3, 4, 5, 6]
* sticker block 53 (ids 106, 107): fits from view 20 on (31 -> 0.3 px rms), ignored views [3, 4, 5, 6]
* layer height from the fit: 31.01 mm; lattice offset from the table: +4.65 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 4.69 / max 7.12 mm, 37 blocks pushed apart by up to 3.31 mm
* twin fidelity: of 494 real marker detections (all views) the twin shows the same ID in the same place for 89.1 % (wrong ID there: 11, not found: 43), median centre shift 12.4 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.04 deg -> stable.
