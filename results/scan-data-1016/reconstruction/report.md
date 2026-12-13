# Tower reconstruction

Tower yaw -44.11 deg, centre (375.4, -11.7) mm in the robot base frame.
51/54 blocks reconstructed; missing: [26, 35, 38].

## Self-consistency (no ground truth needed)

* reprojection error per block (px): median 0.37, max 0.59
* height residual to the 30 mm layer lattice: 0.96 mm rms; max tilt 2.60 deg
* neighbour gap inside layers: {'mean': 2.434677037175082, 'std': 9.669742169768538, 'min': -4.026631190822832}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 2.09 mm, 90th percentile 3.69 mm, yaw median 0.48 deg (43 blocks); blocks differing by more than 5 mm: [29]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 0, 'medium': 46, 'low': 5}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 158.88 mm
* hand-eye correction found by the joint fit: [2.07, -0.56, -6.14] mm, 0.58 deg
* layer height from the fit: 30.98 mm; lattice offset from the table: +1.70 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.75 / max 4.01 mm, 32 blocks pushed apart by up to 3.75 mm
* twin fidelity: of 155 real marker detections (all views) the twin shows the same ID in the same place for 94.8 % (wrong ID there: 0, not found: 8), median centre shift 4.1 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 3.47 mm, max rotation 1.53 deg -> stable.
