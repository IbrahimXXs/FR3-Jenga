# Tower reconstruction

Tower yaw -44.39 deg, centre (376.0, -11.2) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.03 mm, std 0.99 mm, max 2.50 mm (49 blocks)
* reprojection error per block (px): median 0.73, max 2.35
* height residual to the 30 mm layer lattice: 0.89 mm rms; max tilt 3.06 deg
* neighbour gap inside layers: {'mean': 2.69466966389164, 'std': 9.277380415088784, 'min': -5.5485886369415205}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.78 mm, 90th percentile 1.55 mm, yaw median 0.16 deg (49 blocks); blocks differing by more than 5 mm: [0, 1]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 49, 'medium': 0, 'low': 5}
* printed sticker size from the fit: 19.00 mm (assumed 20.0 mm, scale 0.950); block length 151.77 mm
* hand-eye correction found by the joint fit: [1.28, -1.67, -6.46] mm, 0.39 deg
* layer height from the fit: 31.10 mm; lattice offset from the table: +0.62 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 0.76 / max 2.26 mm, 35 blocks pushed apart by up to 4.16 mm
* twin fidelity: of 387 real marker detections (all views) the twin shows the same ID in the same place for 94.6 % (wrong ID there: 0, not found: 21), median centre shift 6.3 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.87 mm, max rotation 0.28 deg -> stable.
