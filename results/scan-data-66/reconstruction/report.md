# Tower reconstruction

Tower yaw 127.04 deg, centre (604.0, -15.5) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.12 mm, std 0.84 mm, max 1.96 mm (47 blocks)
* reprojection error per block (px): median 1.55, max 3.54
* height residual to the 30 mm layer lattice: 1.22 mm rms; max tilt 2.27 deg
* neighbour gap inside layers: {'mean': 1.0776083697020573, 'std': 1.7511942020904452, 'min': -3.2688262022306653}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.27 mm, 90th percentile 3.01 mm, yaw median 0.51 deg (54 blocks); blocks differing by more than 5 mm: [45]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 46, 'medium': 8, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 152.92 mm
* hand-eye correction found by the joint fit: [1.86, -1.97, -7.03] mm, 0.65 deg
* layer height from the fit: 31.09 mm; lattice offset from the table: +2.65 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.77 / max 5.94 mm, 32 blocks pushed apart by up to 3.04 mm
* twin fidelity: of 594 real marker detections (all views) the twin shows the same ID in the same place for 92.9 % (wrong ID there: 0, not found: 42), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.64 mm, max rotation 0.08 deg -> stable.
