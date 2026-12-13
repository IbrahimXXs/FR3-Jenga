# Tower reconstruction

Tower yaw 126.94 deg, centre (595.6, -8.2) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.07 mm, std 1.08 mm, max 2.71 mm (51 blocks)
* reprojection error per block (px): median 1.44, max 3.87
* height residual to the 30 mm layer lattice: 0.88 mm rms; max tilt 2.09 deg
* neighbour gap inside layers: {'mean': 1.3132254582400569, 'std': 1.5742387640193642, 'min': -1.890575086659088}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.57 mm, 90th percentile 2.98 mm, yaw median 0.71 deg (54 blocks); blocks differing by more than 5 mm: [41]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 51, 'medium': 3, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 152.69 mm
* hand-eye correction found by the joint fit: [1.56, -2.08, -6.72] mm, 0.86 deg
* layer height from the fit: 31.18 mm; lattice offset from the table: +2.12 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.14 / max 4.01 mm, 37 blocks pushed apart by up to 2.85 mm
* twin fidelity: of 634 real marker detections (all views) the twin shows the same ID in the same place for 91.6 % (wrong ID there: 1, not found: 52), median centre shift 5.2 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.05 deg -> stable.
