# Tower reconstruction

Tower yaw 130.62 deg, centre (610.8, -19.5) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.14 mm, std 1.49 mm, max 8.46 mm (49 blocks)
* reprojection error per block (px): median 1.55, max 3.43
* height residual to the 30 mm layer lattice: 1.11 mm rms; max tilt 2.32 deg
* neighbour gap inside layers: {'mean': 1.3278112013009808, 'std': 1.9728541575334417, 'min': -3.0048536705631763}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.37 mm, 90th percentile 2.94 mm, yaw median 0.65 deg (54 blocks); blocks differing by more than 5 mm: [45]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 49, 'medium': 5, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.948); block length 152.75 mm
* hand-eye correction found by the joint fit: [1.58, -1.96, -6.84] mm, 0.85 deg
* layer height from the fit: 31.10 mm; lattice offset from the table: +2.65 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.77 / max 4.80 mm, 35 blocks pushed apart by up to 3.06 mm
* twin fidelity: of 598 real marker detections (all views) the twin shows the same ID in the same place for 93.5 % (wrong ID there: 0, not found: 39), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.87 mm, max rotation 0.11 deg -> stable.
