# Tower reconstruction

Tower yaw 132.31 deg, centre (594.5, -8.0) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.05 mm, std 1.06 mm, max 2.64 mm (53 blocks)
* reprojection error per block (px): median 1.50, max 3.85
* height residual to the 30 mm layer lattice: 0.93 mm rms; max tilt 2.29 deg
* neighbour gap inside layers: {'mean': 1.4244437215148642, 'std': 1.7777886955478477, 'min': -3.448411112788853}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.22 mm, 90th percentile 2.41 mm, yaw median 0.67 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.949); block length 152.67 mm
* hand-eye correction found by the joint fit: [1.63, -1.95, -6.7] mm, 0.88 deg
* layer height from the fit: 31.15 mm; lattice offset from the table: +2.33 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.38 / max 4.28 mm, 32 blocks pushed apart by up to 4.20 mm
* twin fidelity: of 646 real marker detections (all views) the twin shows the same ID in the same place for 95.2 % (wrong ID there: 0, not found: 31), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.04 deg -> stable.
