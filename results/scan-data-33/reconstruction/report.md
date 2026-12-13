# Tower reconstruction

Tower yaw 130.30 deg, centre (604.0, -11.3) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.01 mm, std 0.87 mm, max 2.40 mm (46 blocks)
* reprojection error per block (px): median 1.45, max 3.85
* height residual to the 30 mm layer lattice: 1.15 mm rms; max tilt 2.26 deg
* neighbour gap inside layers: {'mean': 1.4107091334559938, 'std': 2.341346185409146, 'min': -4.533352390464013}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.17 mm, 90th percentile 2.98 mm, yaw median 0.58 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 46, 'medium': 8, 'low': 0}
* printed sticker size from the fit: 18.96 mm (assumed 20.0 mm, scale 0.948); block length 152.86 mm
* hand-eye correction found by the joint fit: [1.67, -1.98, -6.75] mm, 0.90 deg
* layer height from the fit: 31.10 mm; lattice offset from the table: +2.65 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.62 / max 5.53 mm, 32 blocks pushed apart by up to 3.92 mm
* twin fidelity: of 572 real marker detections (all views) the twin shows the same ID in the same place for 93.4 % (wrong ID there: 0, not found: 38), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.50 mm, max rotation 0.08 deg -> stable.
