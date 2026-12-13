# Tower reconstruction

Tower yaw 133.36 deg, centre (597.0, -7.1) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.01 mm, std 1.14 mm, max 3.05 mm (52 blocks)
* reprojection error per block (px): median 1.51, max 3.74
* height residual to the 30 mm layer lattice: 1.09 mm rms; max tilt 2.29 deg
* neighbour gap inside layers: {'mean': 1.511308505597228, 'std': 1.861624206334341, 'min': -3.1802705199975994}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.16 mm, 90th percentile 2.54 mm, yaw median 0.73 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 52, 'medium': 2, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.950); block length 152.72 mm
* hand-eye correction found by the joint fit: [1.59, -1.99, -6.77] mm, 0.89 deg
* layer height from the fit: 31.14 mm; lattice offset from the table: +2.35 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.47 / max 5.18 mm, 29 blocks pushed apart by up to 4.01 mm
* twin fidelity: of 636 real marker detections (all views) the twin shows the same ID in the same place for 95.3 % (wrong ID there: 0, not found: 30), median centre shift 5.6 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.05 deg -> stable.
