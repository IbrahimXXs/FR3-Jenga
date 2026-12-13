# Tower reconstruction

Tower yaw -44.17 deg, centre (374.6, -10.4) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.01 mm, std 1.10 mm, max 2.29 mm (50 blocks)
* reprojection error per block (px): median 0.90, max 2.38
* height residual to the 30 mm layer lattice: 0.87 mm rms; max tilt 2.14 deg
* neighbour gap inside layers: {'mean': 0.9213094468200481, 'std': 2.0931658220334275, 'min': -5.1012224580836705}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.68 mm, 90th percentile 1.37 mm, yaw median 0.16 deg (50 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 50, 'medium': 0, 'low': 4}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.949); block length 151.30 mm
* hand-eye correction found by the joint fit: [1.55, -1.91, -5.65] mm, 0.57 deg
* layer height from the fit: 31.09 mm; lattice offset from the table: +0.98 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.00 / max 2.53 mm, 36 blocks pushed apart by up to 4.23 mm
* twin fidelity: of 395 real marker detections (all views) the twin shows the same ID in the same place for 95.9 % (wrong ID there: 0, not found: 16), median centre shift 6.2 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.15 deg -> stable.
