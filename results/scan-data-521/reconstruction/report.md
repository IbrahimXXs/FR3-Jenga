# Tower reconstruction

Tower yaw 127.32 deg, centre (586.1, -7.8) mm in the robot base frame.
51/54 blocks reconstructed; missing: [29, 31, 35].

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.05 mm, std 1.02 mm, max 2.76 mm (50 blocks)
* reprojection error per block (px): median 1.45, max 3.54
* height residual to the 30 mm layer lattice: 0.92 mm rms; max tilt 2.69 deg
* neighbour gap inside layers: {'mean': 4.91913159443901, 'std': 13.335252695591107, 'min': -1.5483191359763337}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.22 mm, 90th percentile 2.54 mm, yaw median 0.49 deg (51 blocks); blocks differing by more than 5 mm: [53]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 50, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.96 mm (assumed 20.0 mm, scale 0.948); block length 152.77 mm
* hand-eye correction found by the joint fit: [1.63, -1.86, -6.69] mm, 0.58 deg
* layer height from the fit: 31.10 mm; lattice offset from the table: +2.48 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.55 / max 4.36 mm, 26 blocks pushed apart by up to 2.91 mm
* twin fidelity: of 587 real marker detections (all views) the twin shows the same ID in the same place for 95.1 % (wrong ID there: 0, not found: 29), median centre shift 5.6 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 2.10 mm, max rotation 2.93 deg -> NOT stable (worst: block_11_2).
