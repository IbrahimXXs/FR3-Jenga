# Tower reconstruction

Tower yaw -44.45 deg, centre (377.0, -12.1) mm in the robot base frame.
53/54 blocks reconstructed; missing: [29].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.12 mm, std 0.96 mm, max 2.02 mm (47 blocks)
* reprojection error per block (px): median 0.77, max 2.24
* height residual to the 30 mm layer lattice: 0.88 mm rms; max tilt 2.41 deg
* neighbour gap inside layers: {'mean': 2.8345559107853577, 'std': 9.435129940532732, 'min': -5.31649501186051}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.73 mm, 90th percentile 1.52 mm, yaw median 0.16 deg (49 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 47, 'medium': 2, 'low': 4}
* printed sticker size from the fit: 19.02 mm (assumed 20.0 mm, scale 0.951); block length 151.87 mm
* hand-eye correction found by the joint fit: [1.25, -1.78, -6.52] mm, 0.39 deg
* layer height from the fit: 31.12 mm; lattice offset from the table: +0.52 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 0.70 / max 2.11 mm, 32 blocks pushed apart by up to 4.09 mm
* twin fidelity: of 379 real marker detections (all views) the twin shows the same ID in the same place for 96.3 % (wrong ID there: 0, not found: 14), median centre shift 6.4 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 2.86 mm, max rotation 0.38 deg -> stable.
