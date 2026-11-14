# Tower reconstruction

Tower yaw 129.95 deg, centre (597.7, -14.9) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.13 mm, std 1.83 mm, max 11.26 mm (53 blocks)
* reprojection error per block (px): median 1.43, max 3.57
* height residual to the 30 mm layer lattice: 0.97 mm rms; max tilt 2.48 deg
* neighbour gap inside layers: {'mean': 1.0089896056064918, 'std': 1.491758699020569, 'min': -3.2791847983541165}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.28 mm, 90th percentile 2.35 mm, yaw median 0.63 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.949); block length 152.68 mm
* hand-eye correction found by the joint fit: [1.5, -1.9, -6.69] mm, 0.91 deg
* layer height from the fit: 31.12 mm; lattice offset from the table: +2.34 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.47 / max 4.26 mm, 34 blocks pushed apart by up to 3.71 mm
* twin fidelity: of 660 real marker detections (all views) the twin shows the same ID in the same place for 93.5 % (wrong ID there: 0, not found: 43), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.06 deg -> stable.
