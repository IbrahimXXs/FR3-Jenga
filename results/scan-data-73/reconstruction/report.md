# Tower reconstruction

Tower yaw 121.17 deg, centre (612.3, -17.6) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.19 mm, std 0.67 mm, max 1.45 mm (35 blocks)
* reprojection error per block (px): median 1.58, max 3.45
* height residual to the 30 mm layer lattice: 1.18 mm rms; max tilt 2.31 deg
* neighbour gap inside layers: {'mean': 1.0671361469859184, 'std': 2.6454489689429237, 'min': -3.4230183423924476}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.31 mm, 90th percentile 2.48 mm, yaw median 0.62 deg (50 blocks); blocks differing by more than 5 mm: [47]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 35, 'medium': 18, 'low': 1}
* printed sticker size from the fit: 18.95 mm (assumed 20.0 mm, scale 0.947); block length 152.82 mm
* hand-eye correction found by the joint fit: [1.43, -1.8, -6.86] mm, 0.85 deg

## Blocks that moved during the scan

Their observations from earlier views disagreed with later ones (a block was bumped or false detections); each is reconstructed from its latest consistent views only:

* sticker block 4 (ids 8, 9): fits from view 6 on (7 -> 0.8 px rms), ignored views [2]
* layer height from the fit: 31.08 mm; lattice offset from the table: +2.62 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.63 / max 6.30 mm, 34 blocks pushed apart by up to 3.11 mm
* twin fidelity: of 533 real marker detections (all views) the twin shows the same ID in the same place for 88.2 % (wrong ID there: 0, not found: 63), median centre shift 5.9 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.83 mm, max rotation 0.11 deg -> stable.
