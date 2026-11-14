# Tower reconstruction

Tower yaw 130.13 deg, centre (594.1, -15.1) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.04 mm, std 1.02 mm, max 2.56 mm (54 blocks)
* reprojection error per block (px): median 1.56, max 3.49
* height residual to the 30 mm layer lattice: 0.92 mm rms; max tilt 2.42 deg
* neighbour gap inside layers: {'mean': 1.023245183178076, 'std': 1.4806905830354822, 'min': -3.017571981088443}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.38 mm, 90th percentile 2.39 mm, yaw median 0.75 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.96 mm (assumed 20.0 mm, scale 0.948); block length 152.74 mm
* hand-eye correction found by the joint fit: [1.66, -1.95, -6.79] mm, 0.91 deg
* layer height from the fit: 31.12 mm; lattice offset from the table: +2.38 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.41 / max 4.27 mm, 33 blocks pushed apart by up to 3.70 mm
* twin fidelity: of 679 real marker detections (all views) the twin shows the same ID in the same place for 95.1 % (wrong ID there: 0, not found: 33), median centre shift 5.9 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.44 mm, max rotation 0.04 deg -> stable.
