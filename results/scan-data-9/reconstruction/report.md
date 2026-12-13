# Tower reconstruction

Tower yaw 130.63 deg, centre (591.8, -12.6) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.14 mm, std 1.11 mm, max 2.91 mm (54 blocks)
* reprojection error per block (px): median 1.55, max 3.81
* height residual to the 30 mm layer lattice: 0.91 mm rms; max tilt 2.09 deg
* neighbour gap inside layers: {'mean': 1.3499116318145754, 'std': 1.505135918192425, 'min': -2.2058480464487578}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.48 mm, 90th percentile 2.24 mm, yaw median 0.74 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.949); block length 152.63 mm
* hand-eye correction found by the joint fit: [1.78, -2.11, -6.98] mm, 0.90 deg
* layer height from the fit: 31.17 mm; lattice offset from the table: +2.26 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.31 / max 4.23 mm, 35 blocks pushed apart by up to 2.98 mm
* twin fidelity: of 685 real marker detections (all views) the twin shows the same ID in the same place for 94.9 % (wrong ID there: 0, not found: 35), median centre shift 5.4 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.01 deg -> stable.
