# Tower reconstruction

Tower yaw 127.84 deg, centre (590.0, -8.9) mm in the robot base frame.
47/54 blocks reconstructed; missing: [22, 29, 31, 35, 42, 47, 52].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.41 mm, std 1.75 mm, max 6.45 mm (40 blocks)
* reprojection error per block (px): median 1.14, max 3.77
* height residual to the 30 mm layer lattice: 1.10 mm rms; max tilt 2.41 deg
* neighbour gap inside layers: {'mean': 11.373414991407255, 'std': 19.547192246640233, 'min': -2.2063847551963836}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.79 mm, 90th percentile 3.42 mm, yaw median 0.52 deg (47 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 40, 'medium': 7, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 152.66 mm
* hand-eye correction found by the joint fit: [2.08, -1.99, -6.58] mm, 0.75 deg
* layer height from the fit: 31.12 mm; lattice offset from the table: +2.43 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.52 / max 4.90 mm, 20 blocks pushed apart by up to 2.24 mm
* twin fidelity: of 486 real marker detections (all views) the twin shows the same ID in the same place for 90.3 % (wrong ID there: 0, not found: 47), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 23.44 mm, max rotation 16.91 deg -> NOT stable (worst: block_17_0).
