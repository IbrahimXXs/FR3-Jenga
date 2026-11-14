# Tower reconstruction

Tower yaw 130.18 deg, centre (599.1, -14.8) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.11 mm, std 1.91 mm, max 12.09 mm (52 blocks)
* reprojection error per block (px): median 1.47, max 3.56
* height residual to the 30 mm layer lattice: 0.96 mm rms; max tilt 2.46 deg
* neighbour gap inside layers: {'mean': 0.9415992595434699, 'std': 1.5508592973555737, 'min': -3.5764909108003256}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.21 mm, 90th percentile 2.80 mm, yaw median 0.61 deg (54 blocks); blocks differing by more than 5 mm: [35]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 52, 'medium': 2, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.949); block length 152.74 mm
* hand-eye correction found by the joint fit: [1.54, -1.97, -6.65] mm, 0.91 deg
* layer height from the fit: 31.11 mm; lattice offset from the table: +2.50 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.58 / max 4.35 mm, 33 blocks pushed apart by up to 3.34 mm
* twin fidelity: of 629 real marker detections (all views) the twin shows the same ID in the same place for 94.1 % (wrong ID there: 0, not found: 37), median centre shift 5.6 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.47 mm, max rotation 0.06 deg -> stable.
