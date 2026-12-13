# Tower reconstruction

Tower yaw 129.77 deg, centre (587.4, -10.2) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.33 mm, std 0.80 mm, max 2.10 mm (54 blocks)
* reprojection error per block (px): median 1.37, max 2.34
* height residual to the 30 mm layer lattice: 1.06 mm rms; max tilt 2.64 deg
* neighbour gap inside layers: {'mean': 1.4360713977852517, 'std': 1.6526413350094922, 'min': -1.6555069783942833}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.10 mm, 90th percentile 1.66 mm, yaw median 0.52 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 19.01 mm (assumed 20.0 mm, scale 0.950); block length 152.96 mm
* hand-eye correction found by the joint fit: [1.66, -1.84, -6.61] mm, 0.47 deg
* layer height from the fit: 31.07 mm; lattice offset from the table: +2.81 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.77 / max 4.93 mm, 34 blocks pushed apart by up to 2.75 mm
* twin fidelity: of 502 real marker detections (all views) the twin shows the same ID in the same place for 95.0 % (wrong ID there: 0, not found: 25), median centre shift 8.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.03 deg -> stable.
