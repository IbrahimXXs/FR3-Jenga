# Tower reconstruction

Tower yaw 127.34 deg, centre (586.1, -7.7) mm in the robot base frame.
50/54 blocks reconstructed; missing: [22, 29, 31, 35].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.09 mm, std 1.43 mm, max 7.34 mm (49 blocks)
* reprojection error per block (px): median 1.34, max 3.75
* height residual to the 30 mm layer lattice: 0.92 mm rms; max tilt 2.54 deg
* neighbour gap inside layers: {'mean': 6.607763549278507, 'std': 15.704663079269958, 'min': -1.5892067122315612}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.39 mm, 90th percentile 2.56 mm, yaw median 0.63 deg (50 blocks); blocks differing by more than 5 mm: [38, 41]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 49, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 152.61 mm
* hand-eye correction found by the joint fit: [1.76, -2.01, -6.69] mm, 0.49 deg
* layer height from the fit: 31.12 mm; lattice offset from the table: +2.37 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.42 / max 4.32 mm, 23 blocks pushed apart by up to 2.93 mm
* twin fidelity: of 563 real marker detections (all views) the twin shows the same ID in the same place for 94.7 % (wrong ID there: 0, not found: 30), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 2.13 mm, max rotation 2.94 deg -> NOT stable (worst: block_11_2).
