# Tower reconstruction

Tower yaw -43.39 deg, centre (376.9, -15.5) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.03 mm, std 1.16 mm, max 3.07 mm (53 blocks)
* reprojection error per block (px): median 1.20, max 2.14
* height residual to the 30 mm layer lattice: 1.01 mm rms; max tilt 1.86 deg
* neighbour gap inside layers: {'mean': 2.887201343729095, 'std': 9.465799500549497, 'min': -3.266096703303134}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.77 mm, 90th percentile 1.99 mm, yaw median 0.34 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 19.02 mm (assumed 20.0 mm, scale 0.951); block length 153.14 mm
* hand-eye correction found by the joint fit: [1.48, -1.73, -7.79] mm, 0.46 deg
* layer height from the fit: 31.09 mm; lattice offset from the table: +1.07 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.06 / max 3.43 mm, 31 blocks pushed apart by up to 2.63 mm
* twin fidelity: of 574 real marker detections (all views) the twin shows the same ID in the same place for 96.7 % (wrong ID there: 0, not found: 19), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 1.02 mm, max rotation 0.27 deg -> stable.
