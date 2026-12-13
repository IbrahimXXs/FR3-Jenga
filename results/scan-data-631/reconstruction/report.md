# Tower reconstruction

Tower yaw 127.30 deg, centre (588.0, -8.7) mm in the robot base frame.
48/54 blocks reconstructed; missing: [22, 29, 31, 35, 47, 52].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.15 mm, std 0.77 mm, max 1.84 mm (42 blocks)
* reprojection error per block (px): median 1.40, max 3.80
* height residual to the 30 mm layer lattice: 1.22 mm rms; max tilt 2.45 deg
* neighbour gap inside layers: {'mean': 9.589458354964801, 'std': 18.285933935712194, 'min': -2.987920502980336}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.70 mm, 90th percentile 3.09 mm, yaw median 0.51 deg (48 blocks); blocks differing by more than 5 mm: [50]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 42, 'medium': 6, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 152.68 mm
* hand-eye correction found by the joint fit: [1.87, -1.94, -6.7] mm, 0.51 deg

## Blocks that moved during the scan

Their observations from earlier views disagreed with later ones (a block was bumped or false detections); each is reconstructed from its latest consistent views only:

* sticker block 50 (ids 100, 101): fits from view 22 on (4 -> 0.2 px rms), ignored views [13, 15, 16, 17, 19, 20, 21]
* layer height from the fit: 31.07 mm; lattice offset from the table: +2.52 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.71 / max 5.46 mm, 21 blocks pushed apart by up to 2.55 mm
* twin fidelity: of 544 real marker detections (all views) the twin shows the same ID in the same place for 93.6 % (wrong ID there: 0, not found: 35), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 24.57 mm, max rotation 17.38 deg -> NOT stable (worst: block_17_0).
