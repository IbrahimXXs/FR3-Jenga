# Tower reconstruction

Tower yaw 127.84 deg, centre (590.6, -9.6) mm in the robot base frame.
46/54 blocks reconstructed; missing: [11, 22, 29, 31, 35, 42, 47, 52].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.65 mm, std 1.67 mm, max 8.57 mm (39 blocks)
* reprojection error per block (px): median 1.19, max 3.98
* height residual to the 30 mm layer lattice: 1.09 mm rms; max tilt 2.48 deg
* neighbour gap inside layers: {'mean': 11.636820631868256, 'std': 19.72815126735246, 'min': -2.4850200550581847}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.95 mm, 90th percentile 3.50 mm, yaw median 0.56 deg (46 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 39, 'medium': 7, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.949); block length 152.81 mm
* hand-eye correction found by the joint fit: [2.06, -2.0, -6.63] mm, 0.70 deg
* layer height from the fit: 31.11 mm; lattice offset from the table: +2.47 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.54 / max 4.96 mm, 20 blocks pushed apart by up to 2.44 mm
* twin fidelity: of 488 real marker detections (all views) the twin shows the same ID in the same place for 90.6 % (wrong ID there: 0, not found: 46), median centre shift 5.5 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 581.25 mm, max rotation 180.00 deg -> NOT stable (worst: block_17_0).
