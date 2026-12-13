# Tower reconstruction

Tower yaw 129.01 deg, centre (596.7, -15.4) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.11 mm, std 0.88 mm, max 2.19 mm (52 blocks)
* reprojection error per block (px): median 1.51, max 3.52
* height residual to the 30 mm layer lattice: 0.98 mm rms; max tilt 2.52 deg
* neighbour gap inside layers: {'mean': 1.026369090754507, 'std': 1.5477151144026813, 'min': -3.1551461752709757}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.29 mm, 90th percentile 2.54 mm, yaw median 0.62 deg (54 blocks); blocks differing by more than 5 mm: [45]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 52, 'medium': 2, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 152.79 mm
* hand-eye correction found by the joint fit: [1.57, -1.87, -6.75] mm, 0.91 deg
* layer height from the fit: 31.12 mm; lattice offset from the table: +2.43 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.59 / max 4.32 mm, 34 blocks pushed apart by up to 3.90 mm
* twin fidelity: of 655 real marker detections (all views) the twin shows the same ID in the same place for 94.5 % (wrong ID there: 0, not found: 36), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.51 mm, max rotation 0.07 deg -> stable.
