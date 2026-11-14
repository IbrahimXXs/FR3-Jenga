# Tower reconstruction

Tower yaw 129.81 deg, centre (598.5, -14.9) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.15 mm, std 1.80 mm, max 10.71 mm (54 blocks)
* reprojection error per block (px): median 1.47, max 3.56
* height residual to the 30 mm layer lattice: 0.93 mm rms; max tilt 2.52 deg
* neighbour gap inside layers: {'mean': 1.0097657567009326, 'std': 1.5868421492913731, 'min': -3.2419414688571733}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.19 mm, 90th percentile 2.39 mm, yaw median 0.57 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.949); block length 152.74 mm
* hand-eye correction found by the joint fit: [1.54, -1.89, -6.66] mm, 0.92 deg
* layer height from the fit: 31.11 mm; lattice offset from the table: +2.46 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.54 / max 4.34 mm, 32 blocks pushed apart by up to 3.11 mm
* twin fidelity: of 639 real marker detections (all views) the twin shows the same ID in the same place for 94.7 % (wrong ID there: 0, not found: 34), median centre shift 5.5 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.06 deg -> stable.
