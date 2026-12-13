# Tower reconstruction

Tower yaw 131.32 deg, centre (453.0, -7.4) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.08 mm, std 0.86 mm, max 2.81 mm (54 blocks)
* reprojection error per block (px): median 0.98, max 2.44
* height residual to the 30 mm layer lattice: 1.01 mm rms; max tilt 2.14 deg
* neighbour gap inside layers: {'mean': 1.0564838679586042, 'std': 1.5402958479462656, 'min': -2.4581217288033583}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.56 mm, 90th percentile 1.00 mm, yaw median 0.18 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 151.81 mm
* hand-eye correction found by the joint fit: [0.77, -2.16, -5.85] mm, 0.44 deg
* layer height from the fit: 31.05 mm; lattice offset from the table: +1.94 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.90 / max 4.09 mm, 33 blocks pushed apart by up to 2.86 mm
* twin fidelity: of 521 real marker detections (all views) the twin shows the same ID in the same place for 94.2 % (wrong ID there: 0, not found: 30), median centre shift 6.9 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.02 deg -> stable.
