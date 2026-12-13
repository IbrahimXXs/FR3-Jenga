# Tower reconstruction

Tower yaw -42.81 deg, centre (373.8, -9.8) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.14 mm, std 1.11 mm, max 2.49 mm (51 blocks)
* reprojection error per block (px): median 0.94, max 2.30
* height residual to the 30 mm layer lattice: 0.85 mm rms; max tilt 2.23 deg
* neighbour gap inside layers: {'mean': 0.9283883039122904, 'std': 2.082424750342668, 'min': -5.925530493333858}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.83 mm, 90th percentile 1.49 mm, yaw median 0.19 deg (52 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 51, 'medium': 1, 'low': 2}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.949); block length 151.04 mm
* hand-eye correction found by the joint fit: [1.67, -2.11, -5.72] mm, 0.67 deg
* layer height from the fit: 31.10 mm; lattice offset from the table: +0.98 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.07 / max 2.60 mm, 37 blocks pushed apart by up to 3.72 mm
* twin fidelity: of 397 real marker detections (all views) the twin shows the same ID in the same place for 96.2 % (wrong ID there: 0, not found: 15), median centre shift 6.2 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.12 deg -> stable.
