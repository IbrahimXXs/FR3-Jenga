# Tower reconstruction

Tower yaw -43.87 deg, centre (376.6, -14.7) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.02 mm, std 0.97 mm, max 2.07 mm (54 blocks)
* reprojection error per block (px): median 1.13, max 2.11
* height residual to the 30 mm layer lattice: 0.97 mm rms; max tilt 2.19 deg
* neighbour gap inside layers: {'mean': 3.1072865037877957, 'std': 9.396623718747579, 'min': -2.493400927061878}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.45 mm, 90th percentile 1.49 mm, yaw median 0.14 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 19.01 mm (assumed 20.0 mm, scale 0.951); block length 151.70 mm
* hand-eye correction found by the joint fit: [1.18, -2.03, -6.64] mm, 0.38 deg
* layer height from the fit: 31.07 mm; lattice offset from the table: +0.55 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 0.89 / max 2.36 mm, 29 blocks pushed apart by up to 1.49 mm
* twin fidelity: of 578 real marker detections (all views) the twin shows the same ID in the same place for 96.9 % (wrong ID there: 0, not found: 18), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 1.17 mm, max rotation 0.25 deg -> stable.
