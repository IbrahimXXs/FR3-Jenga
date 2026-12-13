# Tower reconstruction

Tower yaw -43.35 deg, centre (373.9, -8.0) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.01 mm, std 1.09 mm, max 2.37 mm (54 blocks)
* reprojection error per block (px): median 0.92, max 1.86
* height residual to the 30 mm layer lattice: 0.91 mm rms; max tilt 1.94 deg
* neighbour gap inside layers: {'mean': 1.1154806470865894, 'std': 1.4522882580040701, 'min': -2.6555735321983494}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.96 mm, 90th percentile 2.74 mm, yaw median 0.30 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 19.01 mm (assumed 20.0 mm, scale 0.950); block length 152.22 mm
* hand-eye correction found by the joint fit: [0.79, -1.53, -6.88] mm, 0.63 deg
* layer height from the fit: 31.10 mm; lattice offset from the table: +0.49 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 0.70 / max 2.16 mm, 33 blocks pushed apart by up to 3.36 mm
* twin fidelity: of 425 real marker detections (all views) the twin shows the same ID in the same place for 96.5 % (wrong ID there: 0, not found: 15), median centre shift 6.3 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.02 deg -> stable.
