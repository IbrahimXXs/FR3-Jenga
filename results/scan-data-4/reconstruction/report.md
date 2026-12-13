# Tower reconstruction

Tower yaw 133.20 deg, centre (589.9, -9.7) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.80 mm, std 1.57 mm, max 4.23 mm (53 blocks)
* reprojection error per block (px): median 2.41, max 3.54
* height residual to the 30 mm layer lattice: 1.36 mm rms; max tilt 2.36 deg
* neighbour gap inside layers: {'mean': 1.2596467218599725, 'std': 1.8379194807114707, 'min': -2.1346232409442876}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.01 mm, 90th percentile 4.65 mm, yaw median 0.50 deg (54 blocks); blocks differing by more than 5 mm: [4, 16, 42, 53]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 19.01 mm (assumed 20.0 mm, scale 0.951); block length 153.13 mm
* hand-eye correction found by the joint fit: [1.52, -1.71, -6.56] mm, 0.50 deg
* layer height from the fit: 31.09 mm; lattice offset from the table: +2.89 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.83 / max 5.95 mm, 39 blocks pushed apart by up to 4.08 mm
* twin fidelity: of 533 real marker detections (all views) the twin shows the same ID in the same place for 88.6 % (wrong ID there: 0, not found: 61), median centre shift 8.6 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.02 deg -> stable.
