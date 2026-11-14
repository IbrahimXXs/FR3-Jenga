# Tower reconstruction

Tower yaw 130.11 deg, centre (593.6, -14.4) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.03 mm, std 1.11 mm, max 2.64 mm (54 blocks)
* reprojection error per block (px): median 1.47, max 3.61
* height residual to the 30 mm layer lattice: 0.92 mm rms; max tilt 2.57 deg
* neighbour gap inside layers: {'mean': 1.0367498899640815, 'std': 1.5057636283378426, 'min': -3.0515044694318165}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.50 mm, 90th percentile 2.49 mm, yaw median 0.76 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.949); block length 152.74 mm
* hand-eye correction found by the joint fit: [1.73, -1.95, -7.12] mm, 0.92 deg
* layer height from the fit: 31.14 mm; lattice offset from the table: +2.19 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.18 / max 4.14 mm, 33 blocks pushed apart by up to 3.73 mm
* twin fidelity: of 662 real marker detections (all views) the twin shows the same ID in the same place for 95.6 % (wrong ID there: 0, not found: 29), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.44 mm, max rotation 0.03 deg -> stable.
