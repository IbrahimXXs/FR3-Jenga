# Tower reconstruction

Tower yaw 127.08 deg, centre (603.8, -15.7) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.04 mm, std 1.00 mm, max 3.05 mm (47 blocks)
* reprojection error per block (px): median 1.52, max 3.90
* height residual to the 30 mm layer lattice: 1.30 mm rms; max tilt 2.51 deg
* neighbour gap inside layers: {'mean': 1.0995448085888158, 'std': 1.8017570866680335, 'min': -3.134310402494775}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.79 mm, 90th percentile 4.00 mm, yaw median 0.74 deg (54 blocks); blocks differing by more than 5 mm: [45, 46]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 46, 'medium': 8, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.949); block length 152.89 mm
* hand-eye correction found by the joint fit: [1.91, -1.88, -7.03] mm, 0.74 deg
* layer height from the fit: 31.11 mm; lattice offset from the table: +2.69 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.73 / max 6.23 mm, 31 blocks pushed apart by up to 3.04 mm
* twin fidelity: of 599 real marker detections (all views) the twin shows the same ID in the same place for 91.2 % (wrong ID there: 0, not found: 53), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.65 mm, max rotation 0.08 deg -> stable.
