# Tower reconstruction

Tower yaw 129.41 deg, centre (589.6, -3.9) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +1.39 mm, std 1.86 mm, max 5.88 mm (53 blocks)
* reprojection error per block (px): median 1.96, max 3.47
* height residual to the 30 mm layer lattice: 1.26 mm rms; max tilt 2.20 deg
* neighbour gap inside layers: {'mean': 1.3311737998114346, 'std': 1.9756990401578216, 'min': -3.819644558722815}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.96 mm, 90th percentile 3.86 mm, yaw median 0.26 deg (54 blocks); blocks differing by more than 5 mm: [16, 17, 50]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 19.04 mm (assumed 20.0 mm, scale 0.952); block length 152.49 mm
* hand-eye correction found by the joint fit: [0.24, -1.5, -6.17] mm, 0.64 deg
* layer height from the fit: 31.01 mm; lattice offset from the table: +4.89 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 4.81 / max 7.42 mm, 33 blocks pushed apart by up to 5.54 mm
* twin fidelity: of 490 real marker detections (all views) the twin shows the same ID in the same place for 88.8 % (wrong ID there: 0, not found: 55), median centre shift 11.2 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.04 deg -> stable.
