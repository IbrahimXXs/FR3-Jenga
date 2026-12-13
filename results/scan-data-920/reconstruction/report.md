# Tower reconstruction

Tower yaw -44.86 deg, centre (376.4, -14.2) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.31 mm, std 1.10 mm, max 3.14 mm (54 blocks)
* reprojection error per block (px): median 1.27, max 2.21
* height residual to the 30 mm layer lattice: 1.04 mm rms; max tilt 2.14 deg
* neighbour gap inside layers: {'mean': 4.52453150610083, 'std': 12.33597603901098, 'min': -2.999052401529381}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.68 mm, 90th percentile 1.84 mm, yaw median 0.24 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.96 mm (assumed 20.0 mm, scale 0.948); block length 152.78 mm
* hand-eye correction found by the joint fit: [1.25, -1.72, -6.93] mm, 0.41 deg
* layer height from the fit: 31.05 mm; lattice offset from the table: +1.27 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.09 / max 3.71 mm, 28 blocks pushed apart by up to 2.37 mm
* twin fidelity: of 638 real marker detections (all views) the twin shows the same ID in the same place for 96.4 % (wrong ID there: 0, not found: 23), median centre shift 6.0 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 1.22 mm, max rotation 0.25 deg -> stable.
