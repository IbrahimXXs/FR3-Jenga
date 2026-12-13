# Tower reconstruction

Tower yaw 125.81 deg, centre (607.6, -19.5) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.10 mm, std 0.83 mm, max 2.40 mm (46 blocks)
* reprojection error per block (px): median 1.56, max 3.47
* height residual to the 30 mm layer lattice: 1.17 mm rms; max tilt 2.33 deg
* neighbour gap inside layers: {'mean': 1.092338985625169, 'std': 2.1082249887083155, 'min': -3.36717682330423}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.52 mm, 90th percentile 3.25 mm, yaw median 0.69 deg (54 blocks); blocks differing by more than 5 mm: [45, 46]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 44, 'medium': 10, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.948); block length 152.92 mm
* hand-eye correction found by the joint fit: [1.62, -1.87, -6.94] mm, 0.85 deg
* layer height from the fit: 31.08 mm; lattice offset from the table: +2.79 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.81 / max 5.89 mm, 32 blocks pushed apart by up to 3.07 mm
* twin fidelity: of 580 real marker detections (all views) the twin shows the same ID in the same place for 93.1 % (wrong ID there: 0, not found: 40), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.77 mm, max rotation 0.11 deg -> stable.
