# Tower reconstruction

Tower yaw 129.95 deg, centre (584.1, -7.8) mm in the robot base frame.
53/54 blocks reconstructed; missing: [31].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.05 mm, std 0.93 mm, max 2.41 mm (53 blocks)
* reprojection error per block (px): median 1.44, max 3.36
* height residual to the 30 mm layer lattice: 0.87 mm rms; max tilt 2.38 deg
* neighbour gap inside layers: {'mean': 3.2580418800958495, 'std': 9.618151023227256, 'min': -2.8468257641137695}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.88 mm, 90th percentile 3.44 mm, yaw median 0.86 deg (53 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 152.56 mm
* hand-eye correction found by the joint fit: [2.18, -1.97, -6.6] mm, 0.55 deg
* layer height from the fit: 31.11 mm; lattice offset from the table: +2.50 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.56 / max 4.52 mm, 30 blocks pushed apart by up to 4.22 mm
* twin fidelity: of 651 real marker detections (all views) the twin shows the same ID in the same place for 95.1 % (wrong ID there: 0, not found: 32), median centre shift 6.2 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.75 mm, max rotation 0.93 deg -> stable.
