# Tower reconstruction

Tower yaw -43.58 deg, centre (373.4, -9.8) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.01 mm, std 1.28 mm, max 4.84 mm (51 blocks)
* reprojection error per block (px): median 0.98, max 2.26
* height residual to the 30 mm layer lattice: 0.85 mm rms; max tilt 2.65 deg
* neighbour gap inside layers: {'mean': 0.9760156631654147, 'std': 1.9967457608530248, 'min': -4.008823301806755}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.99 mm, 90th percentile 1.68 mm, yaw median 0.17 deg (52 blocks); blocks differing by more than 5 mm: [0]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 51, 'medium': 1, 'low': 2}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.949); block length 151.07 mm
* hand-eye correction found by the joint fit: [1.66, -2.07, -5.56] mm, 0.66 deg
* layer height from the fit: 31.08 mm; lattice offset from the table: +1.17 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.30 / max 2.76 mm, 37 blocks pushed apart by up to 3.71 mm
* twin fidelity: of 405 real marker detections (all views) the twin shows the same ID in the same place for 96.0 % (wrong ID there: 0, not found: 16), median centre shift 6.3 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.03 deg -> stable.
