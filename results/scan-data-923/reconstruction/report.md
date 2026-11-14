# Tower reconstruction

Tower yaw -44.72 deg, centre (376.9, -14.0) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.05 mm, std 0.82 mm, max 1.74 mm (53 blocks)
* reprojection error per block (px): median 1.30, max 2.59
* height residual to the 30 mm layer lattice: 0.98 mm rms; max tilt 1.96 deg
* neighbour gap inside layers: {'mean': 7.1212280785630995, 'std': 15.58467806462296, 'min': -3.6280937977227894}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.65 mm, 90th percentile 1.79 mm, yaw median 0.24 deg (53 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.949); block length 152.51 mm
* hand-eye correction found by the joint fit: [1.24, -1.43, -6.66] mm, 0.38 deg
* layer height from the fit: 31.06 mm; lattice offset from the table: +0.85 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 0.83 / max 3.04 mm, 27 blocks pushed apart by up to 3.04 mm
* twin fidelity: of 617 real marker detections (all views) the twin shows the same ID in the same place for 97.6 % (wrong ID there: 0, not found: 15), median centre shift 5.9 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 1.20 mm, max rotation 0.30 deg -> stable.
