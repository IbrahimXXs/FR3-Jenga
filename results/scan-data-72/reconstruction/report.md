# Tower reconstruction

Tower yaw 124.30 deg, centre (610.8, -16.8) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.15 mm, std 0.89 mm, max 3.27 mm (43 blocks)
* reprojection error per block (px): median 1.36, max 3.49
* height residual to the 30 mm layer lattice: 1.24 mm rms; max tilt 2.28 deg
* neighbour gap inside layers: {'mean': 1.1222639597007664, 'std': 2.1415052106023933, 'min': -3.36906079646615}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.26 mm, 90th percentile 3.35 mm, yaw median 0.66 deg (54 blocks); blocks differing by more than 5 mm: [45]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 42, 'medium': 12, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.948); block length 152.87 mm
* hand-eye correction found by the joint fit: [1.65, -1.84, -6.95] mm, 0.87 deg
* layer height from the fit: 31.10 mm; lattice offset from the table: +2.57 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.63 / max 6.10 mm, 32 blocks pushed apart by up to 3.57 mm
* twin fidelity: of 562 real marker detections (all views) the twin shows the same ID in the same place for 90.2 % (wrong ID there: 0, not found: 55), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.82 mm, max rotation 0.11 deg -> stable.
