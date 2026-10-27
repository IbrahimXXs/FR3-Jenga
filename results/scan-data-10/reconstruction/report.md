# Tower reconstruction

Tower yaw 130.64 deg, centre (591.9, -12.6) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.09 mm, std 1.07 mm, max 2.74 mm (54 blocks)
* reprojection error per block (px): median 1.55, max 3.59
* height residual to the 30 mm layer lattice: 0.91 mm rms; max tilt 2.06 deg
* neighbour gap inside layers: {'mean': 1.3915437035788274, 'std': 1.506125188339571, 'min': -2.0955913861363253}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.37 mm, 90th percentile 2.29 mm, yaw median 0.70 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.949); block length 152.64 mm
* hand-eye correction found by the joint fit: [1.75, -2.06, -6.9] mm, 0.89 deg
* layer height from the fit: 31.17 mm; lattice offset from the table: +2.13 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.14 / max 4.03 mm, 35 blocks pushed apart by up to 2.96 mm
* twin fidelity: of 691 real marker detections (all views) the twin shows the same ID in the same place for 94.5 % (wrong ID there: 0, not found: 38), median centre shift 5.4 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.02 deg -> stable.
