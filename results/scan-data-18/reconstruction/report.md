# Tower reconstruction

Tower yaw 130.91 deg, centre (589.6, -7.5) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.02 mm, std 1.18 mm, max 2.80 mm (54 blocks)
* reprojection error per block (px): median 1.46, max 3.83
* height residual to the 30 mm layer lattice: 0.93 mm rms; max tilt 2.35 deg
* neighbour gap inside layers: {'mean': 1.1381545776972604, 'std': 1.5872380317313282, 'min': -3.489700924495992}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.30 mm, 90th percentile 2.32 mm, yaw median 0.70 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.949); block length 152.65 mm
* hand-eye correction found by the joint fit: [1.66, -1.97, -7.08] mm, 0.90 deg
* layer height from the fit: 31.14 mm; lattice offset from the table: +2.27 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.28 / max 4.31 mm, 30 blocks pushed apart by up to 4.18 mm
* twin fidelity: of 669 real marker detections (all views) the twin shows the same ID in the same place for 95.8 % (wrong ID there: 0, not found: 28), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.01 deg -> stable.
