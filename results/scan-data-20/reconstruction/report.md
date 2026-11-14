# Tower reconstruction

Tower yaw 132.09 deg, centre (591.6, -6.4) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.01 mm, std 1.08 mm, max 2.71 mm (53 blocks)
* reprojection error per block (px): median 1.50, max 3.89
* height residual to the 30 mm layer lattice: 0.93 mm rms; max tilt 2.33 deg
* neighbour gap inside layers: {'mean': 1.2085605135137898, 'std': 1.877687065245534, 'min': -3.490597989449097}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.37 mm, 90th percentile 2.36 mm, yaw median 0.64 deg (54 blocks); blocks differing by more than 5 mm: [4]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.949); block length 152.58 mm
* hand-eye correction found by the joint fit: [1.5, -1.99, -6.67] mm, 0.88 deg
* layer height from the fit: 31.15 mm; lattice offset from the table: +2.26 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.20 / max 4.20 mm, 30 blocks pushed apart by up to 4.22 mm
* twin fidelity: of 655 real marker detections (all views) the twin shows the same ID in the same place for 94.8 % (wrong ID there: 0, not found: 34), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.02 deg -> stable.
