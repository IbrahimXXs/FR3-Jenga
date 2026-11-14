# Tower reconstruction

Tower yaw -44.39 deg, centre (375.9, -11.1) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.04 mm, std 0.98 mm, max 2.25 mm (49 blocks)
* reprojection error per block (px): median 0.77, max 2.36
* height residual to the 30 mm layer lattice: 0.89 mm rms; max tilt 2.34 deg
* neighbour gap inside layers: {'mean': 2.722576180789298, 'std': 9.306287232854054, 'min': -5.492915451113619}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.71 mm, 90th percentile 1.48 mm, yaw median 0.19 deg (50 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 49, 'medium': 1, 'low': 4}
* printed sticker size from the fit: 19.00 mm (assumed 20.0 mm, scale 0.950); block length 151.89 mm
* hand-eye correction found by the joint fit: [1.44, -1.67, -6.64] mm, 0.43 deg
* layer height from the fit: 31.10 mm; lattice offset from the table: +0.67 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 0.90 / max 2.42 mm, 34 blocks pushed apart by up to 4.15 mm
* twin fidelity: of 390 real marker detections (all views) the twin shows the same ID in the same place for 95.6 % (wrong ID there: 0, not found: 17), median centre shift 6.4 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.95 mm, max rotation 0.28 deg -> stable.
