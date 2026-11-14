# Tower reconstruction

Tower yaw -44.36 deg, centre (376.3, -11.4) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.06 mm, std 0.98 mm, max 2.21 mm (47 blocks)
* reprojection error per block (px): median 0.80, max 2.30
* height residual to the 30 mm layer lattice: 0.86 mm rms; max tilt 2.35 deg
* neighbour gap inside layers: {'mean': 2.7585987944087456, 'std': 9.295967887974584, 'min': -5.734587685494564}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.83 mm, 90th percentile 1.67 mm, yaw median 0.22 deg (50 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 47, 'medium': 3, 'low': 4}
* printed sticker size from the fit: 19.01 mm (assumed 20.0 mm, scale 0.950); block length 151.87 mm
* hand-eye correction found by the joint fit: [1.23, -1.69, -6.47] mm, 0.38 deg
* layer height from the fit: 31.10 mm; lattice offset from the table: +0.59 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 0.77 / max 2.04 mm, 33 blocks pushed apart by up to 4.16 mm
* twin fidelity: of 382 real marker detections (all views) the twin shows the same ID in the same place for 95.0 % (wrong ID there: 0, not found: 19), median centre shift 6.4 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.85 mm, max rotation 0.27 deg -> stable.
