# Tower reconstruction

Tower yaw -43.37 deg, centre (373.0, -7.8) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.05 mm, std 1.14 mm, max 2.68 mm (53 blocks)
* reprojection error per block (px): median 0.99, max 2.19
* height residual to the 30 mm layer lattice: 0.85 mm rms; max tilt 1.79 deg
* neighbour gap inside layers: {'mean': 1.1400021093816297, 'std': 1.5019577327141604, 'min': -2.8244243047336055}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.81 mm, 90th percentile 1.69 mm, yaw median 0.21 deg (53 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 52, 'medium': 1, 'low': 1}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.950); block length 151.42 mm
* hand-eye correction found by the joint fit: [1.41, -2.11, -5.99] mm, 0.75 deg
* layer height from the fit: 31.10 mm; lattice offset from the table: +0.83 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 0.92 / max 2.42 mm, 35 blocks pushed apart by up to 3.48 mm
* twin fidelity: of 409 real marker detections (all views) the twin shows the same ID in the same place for 96.6 % (wrong ID there: 0, not found: 14), median centre shift 6.1 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.03 deg -> stable.
