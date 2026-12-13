# Tower reconstruction

Tower yaw 128.62 deg, centre (596.7, -11.8) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.52 mm, std 1.36 mm, max 3.74 mm (54 blocks)
* reprojection error per block (px): median 1.65, max 2.90
* height residual to the 30 mm layer lattice: 1.08 mm rms; max tilt 2.13 deg
* neighbour gap inside layers: {'mean': 1.8935023531970845, 'std': 2.2968358763736094, 'min': -1.6455751371666494}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.78 mm, 90th percentile 2.24 mm, yaw median 0.51 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 19.00 mm (assumed 20.0 mm, scale 0.950); block length 152.93 mm
* hand-eye correction found by the joint fit: [0.84, -1.66, -6.66] mm, 0.73 deg
* layer height from the fit: 31.12 mm; lattice offset from the table: +2.79 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.72 / max 4.78 mm, 31 blocks pushed apart by up to 1.98 mm
* twin fidelity: of 528 real marker detections (all views) the twin shows the same ID in the same place for 93.2 % (wrong ID there: 0, not found: 36), median centre shift 8.2 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.05 deg -> stable.
