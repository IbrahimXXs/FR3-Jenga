# Tower reconstruction

Tower yaw 130.24 deg, centre (603.2, -11.6) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.07 mm, std 0.96 mm, max 2.45 mm (48 blocks)
* reprojection error per block (px): median 1.54, max 3.78
* height residual to the 30 mm layer lattice: 1.23 mm rms; max tilt 2.41 deg
* neighbour gap inside layers: {'mean': 1.462128018874521, 'std': 2.543300208309736, 'min': -4.542914632888959}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.09 mm, 90th percentile 2.60 mm, yaw median 0.54 deg (54 blocks); blocks differing by more than 5 mm: [35]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 48, 'medium': 6, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.948); block length 152.79 mm
* hand-eye correction found by the joint fit: [1.67, -1.86, -6.79] mm, 0.90 deg

## Blocks that moved during the scan

Their observations from earlier views disagreed with later ones (a block was bumped or false detections); each is reconstructed from its latest consistent views only:

* sticker block 50 (ids 100, 101): fits from view 22 on (4 -> 1.8 px rms), ignored views [15, 16, 19, 20]
* layer height from the fit: 31.09 mm; lattice offset from the table: +2.66 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.69 / max 4.67 mm, 30 blocks pushed apart by up to 3.94 mm
* twin fidelity: of 586 real marker detections (all views) the twin shows the same ID in the same place for 94.5 % (wrong ID there: 0, not found: 32), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.56 mm, max rotation 0.08 deg -> stable.
