# Tower reconstruction

Tower yaw 130.39 deg, centre (602.4, -12.2) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.07 mm, std 0.93 mm, max 2.70 mm (49 blocks)
* reprojection error per block (px): median 1.61, max 3.77
* height residual to the 30 mm layer lattice: 1.09 mm rms; max tilt 2.33 deg
* neighbour gap inside layers: {'mean': 1.5463319308813683, 'std': 2.679749877767256, 'min': -4.322742222726974}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.19 mm, 90th percentile 2.96 mm, yaw median 0.52 deg (53 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 48, 'medium': 6, 'low': 0}
* printed sticker size from the fit: 18.96 mm (assumed 20.0 mm, scale 0.948); block length 152.80 mm
* hand-eye correction found by the joint fit: [1.62, -1.95, -6.81] mm, 0.90 deg
* layer height from the fit: 31.12 mm; lattice offset from the table: +2.51 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.58 / max 5.22 mm, 29 blocks pushed apart by up to 3.99 mm
* twin fidelity: of 587 real marker detections (all views) the twin shows the same ID in the same place for 93.9 % (wrong ID there: 0, not found: 36), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.51 mm, max rotation 0.07 deg -> stable.
