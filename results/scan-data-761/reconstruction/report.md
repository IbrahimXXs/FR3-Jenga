# Tower reconstruction

Tower yaw 129.23 deg, centre (591.3, -9.1) mm in the robot base frame.
44/54 blocks reconstructed; missing: [11, 16, 22, 27, 29, 31, 35, 42, 47, 52].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.61 mm, std 1.55 mm, max 6.88 mm (38 blocks)
* reprojection error per block (px): median 1.21, max 3.73
* height residual to the 30 mm layer lattice: 1.06 mm rms; max tilt 2.46 deg
* neighbour gap inside layers: {'mean': 14.484528875140514, 'std': 21.451574645997933, 'min': -3.7151145025949157}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.80 mm, 90th percentile 3.16 mm, yaw median 0.71 deg (44 blocks); blocks differing by more than 5 mm: [50]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 38, 'medium': 6, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 152.75 mm
* hand-eye correction found by the joint fit: [2.0, -1.92, -6.74] mm, 0.49 deg
* layer height from the fit: 31.14 mm; lattice offset from the table: +2.10 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.20 / max 4.56 mm, 18 blocks pushed apart by up to 2.88 mm
* twin fidelity: of 482 real marker detections (all views) the twin shows the same ID in the same place for 92.3 % (wrong ID there: 0, not found: 37), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 21.01 mm, max rotation 15.96 deg -> NOT stable (worst: block_17_0).
