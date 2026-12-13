# Tower reconstruction

Tower yaw 130.86 deg, centre (589.6, -7.5) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.07 mm, std 1.15 mm, max 2.78 mm (54 blocks)
* reprojection error per block (px): median 1.51, max 3.84
* height residual to the 30 mm layer lattice: 0.93 mm rms; max tilt 2.40 deg
* neighbour gap inside layers: {'mean': 1.1641010680650454, 'std': 1.5645725616739103, 'min': -3.564237126903902}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.17 mm, 90th percentile 2.19 mm, yaw median 0.67 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.950); block length 152.63 mm
* hand-eye correction found by the joint fit: [1.63, -1.93, -6.66] mm, 0.89 deg
* layer height from the fit: 31.14 mm; lattice offset from the table: +2.23 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.25 / max 4.27 mm, 32 blocks pushed apart by up to 4.25 mm
* twin fidelity: of 674 real marker detections (all views) the twin shows the same ID in the same place for 95.5 % (wrong ID there: 0, not found: 30), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.01 deg -> stable.
