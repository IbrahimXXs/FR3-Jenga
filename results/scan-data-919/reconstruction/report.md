# Tower reconstruction

Tower yaw -44.91 deg, centre (376.5, -14.5) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.12 mm, std 1.40 mm, max 6.63 mm (53 blocks)
* reprojection error per block (px): median 1.20, max 3.88
* height residual to the 30 mm layer lattice: 1.08 mm rms; max tilt 2.60 deg
* neighbour gap inside layers: {'mean': 4.461958257071536, 'std': 12.285230693880546, 'min': -3.112020219111278}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.54 mm, 90th percentile 1.45 mm, yaw median 0.17 deg (52 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 19.01 mm (assumed 20.0 mm, scale 0.951); block length 151.58 mm
* hand-eye correction found by the joint fit: [1.74, -2.34, -6.6] mm, 0.54 deg
* layer height from the fit: 31.06 mm; lattice offset from the table: +1.36 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.28 / max 3.22 mm, 26 blocks pushed apart by up to 2.82 mm
* twin fidelity: of 564 real marker detections (all views) the twin shows the same ID in the same place for 96.3 % (wrong ID there: 0, not found: 21), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 1.29 mm, max rotation 0.27 deg -> stable.
