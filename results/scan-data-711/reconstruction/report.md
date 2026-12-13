# Tower reconstruction

Tower yaw 128.23 deg, centre (591.0, -9.6) mm in the robot base frame.
45/54 blocks reconstructed; missing: [11, 22, 27, 29, 31, 35, 42, 47, 52].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +1.04 mm, std 3.07 mm, max 14.98 mm (38 blocks)
* reprojection error per block (px): median 1.42, max 3.53
* height residual to the 30 mm layer lattice: 1.09 mm rms; max tilt 2.62 deg
* neighbour gap inside layers: {'mean': 12.136287638335352, 'std': 19.835312502122626, 'min': -1.7166007649616968}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 2.26 mm, 90th percentile 3.26 mm, yaw median 0.79 deg (45 blocks); blocks differing by more than 5 mm: [53]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 38, 'medium': 7, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.948); block length 152.39 mm
* hand-eye correction found by the joint fit: [1.87, -2.25, -6.73] mm, 0.59 deg
* layer height from the fit: 31.10 mm; lattice offset from the table: +2.55 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.76 / max 4.71 mm, 18 blocks pushed apart by up to 2.09 mm
* twin fidelity: of 482 real marker detections (all views) the twin shows the same ID in the same place for 93.6 % (wrong ID there: 0, not found: 31), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 20.19 mm, max rotation 16.20 deg -> NOT stable (worst: block_17_0).
