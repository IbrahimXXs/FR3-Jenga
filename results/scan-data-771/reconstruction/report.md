# Tower reconstruction

Tower yaw 130.09 deg, centre (592.6, -9.3) mm in the robot base frame.
44/54 blocks reconstructed; missing: [11, 16, 22, 27, 29, 31, 35, 42, 47, 52].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.02 mm, std 1.47 mm, max 4.82 mm (37 blocks)
* reprojection error per block (px): median 1.28, max 3.92
* height residual to the 30 mm layer lattice: 1.25 mm rms; max tilt 2.48 deg
* neighbour gap inside layers: {'mean': 14.593744647877488, 'std': 21.208489028507685, 'min': -3.0499733638674478}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.16 mm, 90th percentile 2.24 mm, yaw median 0.46 deg (44 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 37, 'medium': 7, 'low': 0}
* printed sticker size from the fit: 18.96 mm (assumed 20.0 mm, scale 0.948); block length 152.31 mm
* hand-eye correction found by the joint fit: [1.79, -1.97, -6.48] mm, 0.54 deg

## Blocks that moved during the scan

Their observations from earlier views disagreed with later ones (a block was bumped or false detections); each is reconstructed from its latest consistent views only:

* sticker block 38 (ids 76, 77): fits from view 22 on (5 -> 0.5 px rms), ignored views [18, 19, 20, 21]
* sticker block 49 (ids 98, 99): fits from view 19 on (4 -> 3.9 px rms), ignored views [13, 15, 18]
* sticker block 50 (ids 100, 101): fits from view 22 on (5 -> 0.6 px rms), ignored views [13, 15, 19, 20, 21]
* layer height from the fit: 31.06 mm; lattice offset from the table: +2.73 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.93 / max 5.57 mm, 15 blocks pushed apart by up to 2.07 mm
* twin fidelity: of 470 real marker detections (all views) the twin shows the same ID in the same place for 90.6 % (wrong ID there: 0, not found: 44), median centre shift 5.9 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 26.65 mm, max rotation 20.06 deg -> NOT stable (worst: block_17_0).
