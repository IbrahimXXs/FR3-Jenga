# Tower reconstruction

Tower yaw -44.47 deg, centre (377.2, -12.2) mm in the robot base frame.
53/54 blocks reconstructed; missing: [29].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.14 mm, std 1.00 mm, max 2.02 mm (47 blocks)
* reprojection error per block (px): median 0.81, max 2.26
* height residual to the 30 mm layer lattice: 0.90 mm rms; max tilt 2.46 deg
* neighbour gap inside layers: {'mean': 2.612200331299229, 'std': 9.29515086560455, 'min': -3.8904117369832623}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.65 mm, 90th percentile 1.35 mm, yaw median 0.17 deg (50 blocks); blocks differing by more than 5 mm: [41]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 47, 'medium': 3, 'low': 3}
* printed sticker size from the fit: 19.02 mm (assumed 20.0 mm, scale 0.951); block length 151.85 mm
* hand-eye correction found by the joint fit: [1.22, -1.65, -6.56] mm, 0.38 deg
* layer height from the fit: 31.12 mm; lattice offset from the table: +0.47 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 0.68 / max 2.24 mm, 33 blocks pushed apart by up to 4.09 mm
* twin fidelity: of 377 real marker detections (all views) the twin shows the same ID in the same place for 96.6 % (wrong ID there: 0, not found: 13), median centre shift 6.4 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 3.10 mm, max rotation 0.55 deg -> stable.
