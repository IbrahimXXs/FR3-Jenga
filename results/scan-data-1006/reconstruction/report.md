# Tower reconstruction

Tower yaw -43.14 deg, centre (373.3, -9.6) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.07 mm, std 1.13 mm, max 2.56 mm (52 blocks)
* reprojection error per block (px): median 0.97, max 2.22
* height residual to the 30 mm layer lattice: 0.85 mm rms; max tilt 2.02 deg
* neighbour gap inside layers: {'mean': 0.7868910508333096, 'std': 1.8309048170168916, 'min': -5.5757871514338575}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.01 mm, 90th percentile 1.79 mm, yaw median 0.21 deg (52 blocks); blocks differing by more than 5 mm: [2]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 52, 'medium': 0, 'low': 2}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 151.02 mm
* hand-eye correction found by the joint fit: [1.62, -2.03, -5.65] mm, 0.67 deg
* layer height from the fit: 31.08 mm; lattice offset from the table: +1.14 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.14 / max 2.77 mm, 37 blocks pushed apart by up to 3.68 mm
* twin fidelity: of 408 real marker detections (all views) the twin shows the same ID in the same place for 96.6 % (wrong ID there: 0, not found: 14), median centre shift 6.2 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.05 deg -> stable.
