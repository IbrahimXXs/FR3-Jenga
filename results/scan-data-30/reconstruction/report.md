# Tower reconstruction

Tower yaw 133.32 deg, centre (599.2, -8.9) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.05 mm, std 1.08 mm, max 3.22 mm (49 blocks)
* reprojection error per block (px): median 1.46, max 3.97
* height residual to the 30 mm layer lattice: 1.10 mm rms; max tilt 2.23 deg
* neighbour gap inside layers: {'mean': 1.3541048204294248, 'std': 2.3463866744289934, 'min': -6.37065367404449}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.43 mm, 90th percentile 3.19 mm, yaw median 0.68 deg (54 blocks); blocks differing by more than 5 mm: [4]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 49, 'medium': 5, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.949); block length 152.65 mm
* hand-eye correction found by the joint fit: [1.54, -1.92, -6.74] mm, 0.88 deg
* layer height from the fit: 31.12 mm; lattice offset from the table: +2.42 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.50 / max 5.42 mm, 30 blocks pushed apart by up to 3.44 mm
* twin fidelity: of 592 real marker detections (all views) the twin shows the same ID in the same place for 95.6 % (wrong ID there: 0, not found: 26), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.06 deg -> stable.
