# Tower reconstruction

Tower yaw 126.99 deg, centre (603.6, -15.9) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.05 mm, std 0.81 mm, max 2.18 mm (46 blocks)
* reprojection error per block (px): median 1.58, max 3.55
* height residual to the 30 mm layer lattice: 1.19 mm rms; max tilt 2.34 deg
* neighbour gap inside layers: {'mean': 1.0728544876198436, 'std': 2.049923505149907, 'min': -3.2599457335781152}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.38 mm, 90th percentile 2.83 mm, yaw median 0.64 deg (53 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 46, 'medium': 7, 'low': 1}
* printed sticker size from the fit: 18.96 mm (assumed 20.0 mm, scale 0.948); block length 152.99 mm
* hand-eye correction found by the joint fit: [1.55, -1.84, -6.84] mm, 0.90 deg
* layer height from the fit: 31.09 mm; lattice offset from the table: +2.64 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.77 / max 5.79 mm, 33 blocks pushed apart by up to 3.03 mm
* twin fidelity: of 609 real marker detections (all views) the twin shows the same ID in the same place for 91.6 % (wrong ID there: 0, not found: 51), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.53 mm, max rotation 0.10 deg -> stable.
