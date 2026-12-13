# Tower reconstruction

Tower yaw 132.70 deg, centre (584.2, -10.8) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.08 mm, std 1.14 mm, max 2.88 mm (54 blocks)
* reprojection error per block (px): median 1.44, max 3.77
* height residual to the 30 mm layer lattice: 0.92 mm rms; max tilt 2.28 deg
* neighbour gap inside layers: {'mean': 0.9561323770534437, 'std': 1.4617110635335073, 'min': -3.6209625948548236}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.25 mm, 90th percentile 2.22 mm, yaw median 0.65 deg (54 blocks); blocks differing by more than 5 mm: [22]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.949); block length 152.67 mm
* hand-eye correction found by the joint fit: [1.63, -1.96, -6.98] mm, 0.89 deg
* layer height from the fit: 31.14 mm; lattice offset from the table: +2.18 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.24 / max 4.13 mm, 32 blocks pushed apart by up to 4.17 mm
* twin fidelity: of 679 real marker detections (all views) the twin shows the same ID in the same place for 96.6 % (wrong ID there: 0, not found: 23), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.02 deg -> stable.
