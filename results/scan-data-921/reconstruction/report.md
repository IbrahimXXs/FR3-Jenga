# Tower reconstruction

Tower yaw 130.55 deg, centre (453.3, -8.1) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.12 mm, std 0.97 mm, max 2.68 mm (54 blocks)
* reprojection error per block (px): median 1.04, max 2.82
* height residual to the 30 mm layer lattice: 0.96 mm rms; max tilt 2.17 deg
* neighbour gap inside layers: {'mean': 0.8296719279658481, 'std': 1.3249537562138918, 'min': -2.6566880419269108}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.55 mm, 90th percentile 1.44 mm, yaw median 0.34 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.96 mm (assumed 20.0 mm, scale 0.948); block length 151.55 mm
* hand-eye correction found by the joint fit: [1.1, -2.99, -5.72] mm, 0.62 deg
* layer height from the fit: 31.04 mm; lattice offset from the table: +2.25 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.31 / max 4.34 mm, 36 blocks pushed apart by up to 4.29 mm
* twin fidelity: of 561 real marker detections (all views) the twin shows the same ID in the same place for 94.5 % (wrong ID there: 0, not found: 31), median centre shift 7.4 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.05 deg -> stable.
