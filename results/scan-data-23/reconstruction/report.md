# Tower reconstruction

Tower yaw 132.44 deg, centre (593.5, -6.9) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.02 mm, std 1.36 mm, max 5.97 mm (53 blocks)
* reprojection error per block (px): median 1.51, max 3.84
* height residual to the 30 mm layer lattice: 0.95 mm rms; max tilt 2.32 deg
* neighbour gap inside layers: {'mean': 1.3319062326496989, 'std': 1.7457987237931978, 'min': -3.403903236676248}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.16 mm, 90th percentile 2.55 mm, yaw median 0.68 deg (54 blocks); blocks differing by more than 5 mm: [4]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.99 mm (assumed 20.0 mm, scale 0.949); block length 152.55 mm
* hand-eye correction found by the joint fit: [1.46, -1.95, -6.65] mm, 0.86 deg
* layer height from the fit: 31.15 mm; lattice offset from the table: +2.25 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.32 / max 4.21 mm, 28 blocks pushed apart by up to 4.12 mm
* twin fidelity: of 646 real marker detections (all views) the twin shows the same ID in the same place for 95.5 % (wrong ID there: 0, not found: 29), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.04 deg -> stable.
