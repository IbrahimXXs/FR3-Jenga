# Tower reconstruction

Tower yaw 132.04 deg, centre (590.3, -7.4) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.06 mm, std 1.18 mm, max 2.88 mm (54 blocks)
* reprojection error per block (px): median 1.51, max 3.82
* height residual to the 30 mm layer lattice: 0.95 mm rms; max tilt 2.29 deg
* neighbour gap inside layers: {'mean': 1.214670473828659, 'std': 1.6820827764752981, 'min': -3.4617595982621987}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.28 mm, 90th percentile 2.22 mm, yaw median 0.69 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 152.55 mm
* hand-eye correction found by the joint fit: [1.63, -2.03, -6.81] mm, 0.90 deg
* layer height from the fit: 31.14 mm; lattice offset from the table: +2.33 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.35 / max 4.36 mm, 34 blocks pushed apart by up to 4.18 mm
* twin fidelity: of 674 real marker detections (all views) the twin shows the same ID in the same place for 95.1 % (wrong ID there: 0, not found: 33), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.01 deg -> stable.
