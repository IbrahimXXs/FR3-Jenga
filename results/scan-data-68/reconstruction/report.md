# Tower reconstruction

Tower yaw 129.75 deg, centre (604.9, -18.2) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.04 mm, std 0.92 mm, max 3.75 mm (50 blocks)
* reprojection error per block (px): median 1.43, max 3.52
* height residual to the 30 mm layer lattice: 1.10 mm rms; max tilt 2.25 deg
* neighbour gap inside layers: {'mean': 1.0792715676143216, 'std': 1.8852790891559665, 'min': -2.830456648834481}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.47 mm, 90th percentile 2.65 mm, yaw median 0.68 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 49, 'medium': 5, 'low': 0}
* printed sticker size from the fit: 18.96 mm (assumed 20.0 mm, scale 0.948); block length 152.80 mm
* hand-eye correction found by the joint fit: [1.66, -1.97, -6.91] mm, 0.82 deg
* layer height from the fit: 31.11 mm; lattice offset from the table: +2.59 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.62 / max 5.61 mm, 34 blocks pushed apart by up to 3.05 mm
* twin fidelity: of 613 real marker detections (all views) the twin shows the same ID in the same place for 94.1 % (wrong ID there: 0, not found: 36), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.65 mm, max rotation 0.09 deg -> stable.
