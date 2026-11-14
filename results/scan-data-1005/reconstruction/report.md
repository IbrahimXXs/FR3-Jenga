# Tower reconstruction

Tower yaw -43.69 deg, centre (373.0, -9.3) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.03 mm, std 1.12 mm, max 3.82 mm (52 blocks)
* reprojection error per block (px): median 0.97, max 2.18
* height residual to the 30 mm layer lattice: 0.86 mm rms; max tilt 2.64 deg
* neighbour gap inside layers: {'mean': 0.800380639092293, 'std': 1.790488082583935, 'min': -4.974673805483998}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.94 mm, 90th percentile 1.75 mm, yaw median 0.19 deg (52 blocks); blocks differing by more than 5 mm: [41]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 52, 'medium': 0, 'low': 2}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 151.18 mm
* hand-eye correction found by the joint fit: [1.72, -2.04, -5.81] mm, 0.68 deg
* layer height from the fit: 31.08 mm; lattice offset from the table: +1.11 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.23 / max 2.77 mm, 37 blocks pushed apart by up to 3.73 mm
* twin fidelity: of 412 real marker detections (all views) the twin shows the same ID in the same place for 95.1 % (wrong ID there: 0, not found: 20), median centre shift 6.1 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.04 deg -> stable.
