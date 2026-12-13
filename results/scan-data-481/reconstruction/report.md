# Tower reconstruction

Tower yaw 129.77 deg, centre (585.0, -9.0) mm in the robot base frame.
52/54 blocks reconstructed; missing: [29, 31].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.03 mm, std 0.56 mm, max 1.67 mm (52 blocks)
* reprojection error per block (px): median 1.11, max 3.07
* height residual to the 30 mm layer lattice: 0.95 mm rms; max tilt 2.49 deg
* neighbour gap inside layers: {'mean': 3.3612609367465374, 'std': 9.743834770476461, 'min': -2.8439250942170204}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.21 mm, 90th percentile 2.37 mm, yaw median 0.64 deg (52 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 52, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.96 mm (assumed 20.0 mm, scale 0.948); block length 152.20 mm
* hand-eye correction found by the joint fit: [1.54, -1.91, -6.22] mm, 0.67 deg
* layer height from the fit: 31.10 mm; lattice offset from the table: +2.52 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.58 / max 4.67 mm, 27 blocks pushed apart by up to 4.21 mm
* twin fidelity: of 639 real marker detections (all views) the twin shows the same ID in the same place for 94.8 % (wrong ID there: 0, not found: 33), median centre shift 6.0 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.62 mm, max rotation 0.85 deg -> stable.
