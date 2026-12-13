# Tower reconstruction

Tower yaw -44.82 deg, centre (376.5, -14.4) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.09 mm, std 1.11 mm, max 2.48 mm (54 blocks)
* reprojection error per block (px): median 1.09, max 2.75
* height residual to the 30 mm layer lattice: 1.05 mm rms; max tilt 2.36 deg
* neighbour gap inside layers: {'mean': 3.2531662280033946, 'std': 9.392776235348094, 'min': -1.867411845170544}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.92 mm, 90th percentile 1.86 mm, yaw median 0.15 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 19.02 mm (assumed 20.0 mm, scale 0.951); block length 151.92 mm
* hand-eye correction found by the joint fit: [1.25, -1.85, -7.48] mm, 0.38 deg
* layer height from the fit: 31.13 mm; lattice offset from the table: -0.17 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 0.79 / max 2.34 mm, 26 blocks pushed apart by up to 1.67 mm
* twin fidelity: of 561 real marker detections (all views) the twin shows the same ID in the same place for 96.8 % (wrong ID there: 0, not found: 18), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 1.35 mm, max rotation 0.33 deg -> stable.
