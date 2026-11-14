# Tower reconstruction

Tower yaw -43.11 deg, centre (374.0, -8.8) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.56 mm, std 1.25 mm, max 3.60 mm (40 blocks)
* reprojection error per block (px): median 0.62, max 1.26
* height residual to the 30 mm layer lattice: 0.92 mm rms; max tilt 2.67 deg
* neighbour gap inside layers: {'mean': 1.1004249970143125, 'std': 1.3419308664369656, 'min': -2.164417336862984}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.27 mm, 90th percentile 2.20 mm, yaw median 0.29 deg (54 blocks); blocks differing by more than 5 mm: [16]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 37, 'medium': 17, 'low': 0}
* printed sticker size from the fit: 19.06 mm (assumed 20.0 mm, scale 0.953); block length 151.49 mm
* hand-eye correction found by the joint fit: [1.71, -1.16, -6.9] mm, 0.52 deg
* layer height from the fit: 31.22 mm; lattice offset from the table: -0.24 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 0.63 / max 2.10 mm, 28 blocks pushed apart by up to 2.75 mm
* twin fidelity: of 250 real marker detections (all views) the twin shows the same ID in the same place for 95.2 % (wrong ID there: 0, not found: 12), median centre shift 6.0 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.02 deg -> stable.
