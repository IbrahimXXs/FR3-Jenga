# Tower reconstruction

Tower yaw 127.60 deg, centre (602.0, -16.8) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.08 mm, std 0.90 mm, max 2.64 mm (47 blocks)
* reprojection error per block (px): median 1.56, max 3.52
* height residual to the 30 mm layer lattice: 1.16 mm rms; max tilt 2.45 deg
* neighbour gap inside layers: {'mean': 1.0530313245419365, 'std': 1.806193073732445, 'min': -2.8314786858056955}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.35 mm, 90th percentile 2.86 mm, yaw median 0.54 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 47, 'medium': 7, 'low': 0}
* printed sticker size from the fit: 18.96 mm (assumed 20.0 mm, scale 0.948); block length 152.98 mm
* hand-eye correction found by the joint fit: [1.55, -1.9, -6.78] mm, 0.91 deg
* layer height from the fit: 31.09 mm; lattice offset from the table: +2.65 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.74 / max 5.84 mm, 34 blocks pushed apart by up to 3.02 mm
* twin fidelity: of 605 real marker detections (all views) the twin shows the same ID in the same place for 93.2 % (wrong ID there: 0, not found: 41), median centre shift 5.6 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.62 mm, max rotation 0.08 deg -> stable.
