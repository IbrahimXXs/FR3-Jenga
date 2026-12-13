# Tower reconstruction

Tower yaw 126.98 deg, centre (603.8, -15.7) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.15 mm, std 0.75 mm, max 1.92 mm (47 blocks)
* reprojection error per block (px): median 1.44, max 3.56
* height residual to the 30 mm layer lattice: 1.17 mm rms; max tilt 2.34 deg
* neighbour gap inside layers: {'mean': 1.1035507423628745, 'std': 1.779271328224236, 'min': -3.248438461385936}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.34 mm, 90th percentile 3.06 mm, yaw median 0.52 deg (54 blocks); blocks differing by more than 5 mm: [45]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 45, 'medium': 9, 'low': 0}
* printed sticker size from the fit: 18.96 mm (assumed 20.0 mm, scale 0.948); block length 152.89 mm
* hand-eye correction found by the joint fit: [1.47, -1.88, -6.78] mm, 0.89 deg
* layer height from the fit: 31.09 mm; lattice offset from the table: +2.68 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.81 / max 5.78 mm, 33 blocks pushed apart by up to 3.05 mm
* twin fidelity: of 600 real marker detections (all views) the twin shows the same ID in the same place for 91.5 % (wrong ID there: 0, not found: 51), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.57 mm, max rotation 0.08 deg -> stable.
