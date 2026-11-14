# Tower reconstruction

Tower yaw 130.77 deg, centre (599.4, -15.2) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.20 mm, std 1.74 mm, max 10.10 mm (53 blocks)
* reprojection error per block (px): median 1.55, max 3.57
* height residual to the 30 mm layer lattice: 0.94 mm rms; max tilt 2.46 deg
* neighbour gap inside layers: {'mean': 1.036993550469248, 'std': 1.6306231877010204, 'min': -2.529143660626086}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.33 mm, 90th percentile 2.90 mm, yaw median 0.64 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.95 mm (assumed 20.0 mm, scale 0.948); block length 152.83 mm
* hand-eye correction found by the joint fit: [1.59, -1.99, -6.73] mm, 0.92 deg
* layer height from the fit: 31.12 mm; lattice offset from the table: +2.44 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.53 / max 4.30 mm, 34 blocks pushed apart by up to 3.02 mm
* twin fidelity: of 635 real marker detections (all views) the twin shows the same ID in the same place for 94.0 % (wrong ID there: 0, not found: 38), median centre shift 5.5 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.06 deg -> stable.
