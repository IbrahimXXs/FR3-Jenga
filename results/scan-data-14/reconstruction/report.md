# Tower reconstruction

Tower yaw -44.01 deg, centre (601.7, -8.9) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.02 mm, std 1.23 mm, max 4.19 mm (54 blocks)
* reprojection error per block (px): median 1.49, max 3.65
* height residual to the 30 mm layer lattice: 0.90 mm rms; max tilt 2.05 deg
* neighbour gap inside layers: {'mean': 1.5788964532836145, 'std': 1.795000830277246, 'min': -2.0053050230513514}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.12 mm, 90th percentile 2.50 mm, yaw median 0.67 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.950); block length 152.49 mm
* hand-eye correction found by the joint fit: [1.66, -2.01, -6.71] mm, 0.87 deg
* layer height from the fit: 31.19 mm; lattice offset from the table: +2.14 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.20 / max 3.96 mm, 36 blocks pushed apart by up to 2.84 mm
* twin fidelity: of 670 real marker detections (all views) the twin shows the same ID in the same place for 96.1 % (wrong ID there: 0, not found: 26), median centre shift 5.5 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.46 mm, max rotation 0.06 deg -> stable.
