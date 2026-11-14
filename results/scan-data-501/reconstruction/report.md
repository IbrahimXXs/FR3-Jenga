# Tower reconstruction

Tower yaw 127.97 deg, centre (585.8, -7.9) mm in the robot base frame.
51/54 blocks reconstructed; missing: [29, 31, 35].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.05 mm, std 1.06 mm, max 3.20 mm (50 blocks)
* reprojection error per block (px): median 1.27, max 3.82
* height residual to the 30 mm layer lattice: 0.92 mm rms; max tilt 2.59 deg
* neighbour gap inside layers: {'mean': 4.93976756541457, 'std': 13.4122228596432, 'min': -1.3084926963690817}
* layer parity agreement (alternating directions): 0.98
* repeatability, two disjoint halves of the views: median 1.35 mm, 90th percentile 2.72 mm, yaw median 0.56 deg (51 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 50, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.948); block length 152.60 mm
* hand-eye correction found by the joint fit: [1.89, -2.01, -6.55] mm, 0.52 deg
* layer height from the fit: 31.12 mm; lattice offset from the table: +2.29 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.36 / max 4.25 mm, 28 blocks pushed apart by up to 2.85 mm
* twin fidelity: of 597 real marker detections (all views) the twin shows the same ID in the same place for 94.0 % (wrong ID there: 0, not found: 36), median centre shift 5.6 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 2.05 mm, max rotation 2.51 deg -> NOT stable (worst: block_11_2).
