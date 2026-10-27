# Tower reconstruction

Tower yaw 131.08 deg, centre (593.2, -10.3) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.34 mm, std 0.93 mm, max 2.74 mm (53 blocks)
* reprojection error per block (px): median 1.57, max 2.69
* height residual to the 30 mm layer lattice: 1.03 mm rms; max tilt 2.14 deg
* neighbour gap inside layers: {'mean': 1.4962971197915893, 'std': 2.1544385401073862, 'min': -1.9875531700482703}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.79 mm, 90th percentile 1.91 mm, yaw median 0.51 deg (54 blocks); blocks differing by more than 5 mm: [53]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.950); block length 153.08 mm
* hand-eye correction found by the joint fit: [0.87, -1.75, -6.59] mm, 0.76 deg
* layer height from the fit: 31.09 mm; lattice offset from the table: +2.95 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.96 / max 4.92 mm, 36 blocks pushed apart by up to 2.69 mm
* twin fidelity: of 544 real marker detections (all views) the twin shows the same ID in the same place for 92.1 % (wrong ID there: 0, not found: 43), median centre shift 8.9 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.03 deg -> stable.
