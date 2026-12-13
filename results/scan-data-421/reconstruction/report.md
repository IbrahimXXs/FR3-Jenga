# Tower reconstruction

Tower yaw 129.57 deg, centre (584.1, -7.5) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.15 mm, std 1.14 mm, max 2.60 mm (54 blocks)
* reprojection error per block (px): median 1.45, max 3.46
* height residual to the 30 mm layer lattice: 0.90 mm rms; max tilt 2.51 deg
* neighbour gap inside layers: {'mean': 1.0107636474245014, 'std': 1.3570962227316707, 'min': -3.1771701544613324}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.04 mm, 90th percentile 2.27 mm, yaw median 0.38 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.96 mm (assumed 20.0 mm, scale 0.948); block length 152.80 mm
* hand-eye correction found by the joint fit: [1.98, -2.0, -6.75] mm, 0.52 deg
* layer height from the fit: 31.10 mm; lattice offset from the table: +2.34 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.35 / max 4.31 mm, 30 blocks pushed apart by up to 4.00 mm
* twin fidelity: of 678 real marker detections (all views) the twin shows the same ID in the same place for 95.0 % (wrong ID there: 0, not found: 34), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.44 mm, max rotation 0.03 deg -> stable.
