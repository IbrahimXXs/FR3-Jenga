# Tower reconstruction

Tower yaw 131.67 deg, centre (598.2, -8.4) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.08 mm, std 1.09 mm, max 2.72 mm (51 blocks)
* reprojection error per block (px): median 1.32, max 3.85
* height residual to the 30 mm layer lattice: 1.10 mm rms; max tilt 2.40 deg
* neighbour gap inside layers: {'mean': 1.5243058402065501, 'std': 2.3813991395614416, 'min': -6.182325684031535}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.16 mm, 90th percentile 3.00 mm, yaw median 0.67 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 51, 'medium': 3, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.950); block length 152.69 mm
* hand-eye correction found by the joint fit: [1.48, -1.94, -6.78] mm, 0.87 deg
* layer height from the fit: 31.13 mm; lattice offset from the table: +2.41 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.53 / max 5.29 mm, 30 blocks pushed apart by up to 3.21 mm
* twin fidelity: of 624 real marker detections (all views) the twin shows the same ID in the same place for 93.6 % (wrong ID there: 0, not found: 40), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.05 deg -> stable.
