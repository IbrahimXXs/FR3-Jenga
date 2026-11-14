# Tower reconstruction

Tower yaw -44.01 deg, centre (376.7, -15.9) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.03 mm, std 1.01 mm, max 2.47 mm (54 blocks)
* reprojection error per block (px): median 1.73, max 3.15
* height residual to the 30 mm layer lattice: 1.00 mm rms; max tilt 2.43 deg
* neighbour gap inside layers: {'mean': 2.859436616764081, 'std': 9.432024439383357, 'min': -4.04608477468469}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.85 mm, 90th percentile 1.69 mm, yaw median 0.36 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 152.07 mm
* hand-eye correction found by the joint fit: [1.16, -1.93, -6.54] mm, 0.50 deg
* layer height from the fit: 31.07 mm; lattice offset from the table: +1.06 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 0.99 / max 3.28 mm, 32 blocks pushed apart by up to 1.61 mm
* twin fidelity: of 637 real marker detections (all views) the twin shows the same ID in the same place for 95.9 % (wrong ID there: 0, not found: 26), median centre shift 5.5 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 1.10 mm, max rotation 0.24 deg -> stable.
