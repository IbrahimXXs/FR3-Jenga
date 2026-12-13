# Tower reconstruction

Tower yaw 133.38 deg, centre (605.4, -13.6) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.02 mm, std 1.12 mm, max 3.75 mm (48 blocks)
* reprojection error per block (px): median 1.44, max 3.64
* height residual to the 30 mm layer lattice: 1.09 mm rms; max tilt 2.24 deg
* neighbour gap inside layers: {'mean': 1.616912439343676, 'std': 2.834036644702301, 'min': -6.462670768656337}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.00 mm, 90th percentile 2.68 mm, yaw median 0.56 deg (54 blocks); blocks differing by more than 5 mm: [5]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 47, 'medium': 7, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.949); block length 152.75 mm
* hand-eye correction found by the joint fit: [1.57, -1.92, -6.85] mm, 0.88 deg
* layer height from the fit: 31.13 mm; lattice offset from the table: +2.44 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.50 / max 5.52 mm, 31 blocks pushed apart by up to 3.17 mm
* twin fidelity: of 570 real marker detections (all views) the twin shows the same ID in the same place for 93.7 % (wrong ID there: 0, not found: 36), median centre shift 5.9 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.61 mm, max rotation 0.09 deg -> stable.
