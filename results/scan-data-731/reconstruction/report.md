# Tower reconstruction

Tower yaw 128.25 deg, centre (591.4, -9.4) mm in the robot base frame.
45/54 blocks reconstructed; missing: [11, 22, 27, 29, 31, 35, 42, 47, 52].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +1.21 mm, std 3.77 mm, max 17.94 mm (38 blocks)
* reprojection error per block (px): median 1.41, max 3.20
* height residual to the 30 mm layer lattice: 1.11 mm rms; max tilt 2.40 deg
* neighbour gap inside layers: {'mean': 12.225223590156101, 'std': 19.905520548564006, 'min': -1.6276627672176107}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.56 mm, 90th percentile 3.17 mm, yaw median 0.81 deg (45 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 38, 'medium': 7, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.950); block length 152.33 mm
* hand-eye correction found by the joint fit: [1.43, -2.22, -6.85] mm, 0.57 deg
* layer height from the fit: 31.13 mm; lattice offset from the table: +2.31 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.47 / max 4.64 mm, 18 blocks pushed apart by up to 2.06 mm
* twin fidelity: of 471 real marker detections (all views) the twin shows the same ID in the same place for 93.2 % (wrong ID there: 0, not found: 32), median centre shift 5.4 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 18.57 mm, max rotation 14.49 deg -> NOT stable (worst: block_17_0).
