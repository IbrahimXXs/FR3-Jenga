# Tower reconstruction

Tower yaw -43.51 deg, centre (372.6, -8.4) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.32 mm, std 1.52 mm, max 3.74 mm (47 blocks)
* reprojection error per block (px): median 0.64, max 2.56
* height residual to the 30 mm layer lattice: 1.13 mm rms; max tilt 2.08 deg
* neighbour gap inside layers: {'mean': 1.0096642242272234, 'std': 1.4506529091965261, 'min': -2.3162382554359833}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 2.08 mm, 90th percentile 4.01 mm, yaw median 0.71 deg (54 blocks); blocks differing by more than 5 mm: [47, 51, 52]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 46, 'medium': 8, 'low': 0}
* printed sticker size from the fit: 18.95 mm (assumed 20.0 mm, scale 0.947); block length 151.33 mm
* hand-eye correction found by the joint fit: [-1.35, -1.52, -6.16] mm, 0.70 deg
* layer height from the fit: 31.06 mm; lattice offset from the table: -0.07 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 0.70 / max 2.99 mm, 38 blocks pushed apart by up to 3.51 mm
* twin fidelity: of 305 real marker detections (all views) the twin shows the same ID in the same place for 97.0 % (wrong ID there: 0, not found: 9), median centre shift 5.3 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.03 deg -> stable.
