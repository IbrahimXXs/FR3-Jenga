# Tower reconstruction

Tower yaw -43.94 deg, centre (376.5, -14.7) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.02 mm, std 1.00 mm, max 2.93 mm (54 blocks)
* reprojection error per block (px): median 1.16, max 2.07
* height residual to the 30 mm layer lattice: 0.99 mm rms; max tilt 2.22 deg
* neighbour gap inside layers: {'mean': 3.233969290635412, 'std': 9.42310657791669, 'min': -2.2367046483586157}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.49 mm, 90th percentile 1.24 mm, yaw median 0.16 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 19.02 mm (assumed 20.0 mm, scale 0.951); block length 152.15 mm
* hand-eye correction found by the joint fit: [0.81, -1.61, -7.18] mm, 0.37 deg
* layer height from the fit: 31.10 mm; lattice offset from the table: +0.68 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.12 / max 2.77 mm, 24 blocks pushed apart by up to 1.50 mm
* twin fidelity: of 554 real marker detections (all views) the twin shows the same ID in the same place for 96.4 % (wrong ID there: 0, not found: 20), median centre shift 5.6 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 1.08 mm, max rotation 0.26 deg -> stable.
