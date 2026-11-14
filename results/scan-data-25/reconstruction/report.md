# Tower reconstruction

Tower yaw 132.26 deg, centre (594.9, -7.7) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.07 mm, std 1.04 mm, max 2.52 mm (53 blocks)
* reprojection error per block (px): median 1.45, max 3.92
* height residual to the 30 mm layer lattice: 0.94 mm rms; max tilt 2.28 deg
* neighbour gap inside layers: {'mean': 1.4695519319643975, 'std': 1.8814968543663635, 'min': -3.501045856134144}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.22 mm, 90th percentile 2.23 mm, yaw median 0.68 deg (54 blocks); blocks differing by more than 5 mm: [45]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.949); block length 152.67 mm
* hand-eye correction found by the joint fit: [1.59, -1.96, -6.74] mm, 0.89 deg
* layer height from the fit: 31.14 mm; lattice offset from the table: +2.35 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.42 / max 4.31 mm, 31 blocks pushed apart by up to 4.24 mm
* twin fidelity: of 642 real marker detections (all views) the twin shows the same ID in the same place for 94.5 % (wrong ID there: 0, not found: 35), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.03 deg -> stable.
