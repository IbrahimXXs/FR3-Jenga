# Tower reconstruction

Tower yaw -43.82 deg, centre (376.5, -14.7) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.02 mm, std 1.00 mm, max 1.84 mm (54 blocks)
* reprojection error per block (px): median 1.26, max 2.64
* height residual to the 30 mm layer lattice: 1.01 mm rms; max tilt 2.07 deg
* neighbour gap inside layers: {'mean': 3.1282085440707803, 'std': 9.419522294556092, 'min': -2.5622323708273873}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.47 mm, 90th percentile 1.67 mm, yaw median 0.28 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.949); block length 152.00 mm
* hand-eye correction found by the joint fit: [0.76, -1.71, -6.74] mm, 0.30 deg
* layer height from the fit: 31.08 mm; lattice offset from the table: +0.47 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 0.86 / max 2.37 mm, 23 blocks pushed apart by up to 1.49 mm
* twin fidelity: of 570 real marker detections (all views) the twin shows the same ID in the same place for 97.0 % (wrong ID there: 0, not found: 17), median centre shift 5.3 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 1.07 mm, max rotation 0.31 deg -> stable.
