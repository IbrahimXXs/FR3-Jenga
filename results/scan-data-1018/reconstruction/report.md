# Tower reconstruction

Tower yaw -44.35 deg, centre (377.2, -11.5) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.10 mm, std 1.36 mm, max 5.98 mm (53 blocks)
* reprojection error per block (px): median 1.43, max 3.20
* height residual to the 30 mm layer lattice: 1.03 mm rms; max tilt 1.86 deg
* neighbour gap inside layers: {'mean': 3.066568714370369, 'std': 9.333812885521196, 'min': -2.2082959727896325}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.61 mm, 90th percentile 1.42 mm, yaw median 0.25 deg (53 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 0, 'low': 1}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 151.95 mm
* hand-eye correction found by the joint fit: [1.12, -1.39, -6.34] mm, 0.41 deg
* layer height from the fit: 31.02 mm; lattice offset from the table: +1.61 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.56 / max 3.60 mm, 30 blocks pushed apart by up to 1.69 mm
* twin fidelity: of 598 real marker detections (all views) the twin shows the same ID in the same place for 96.0 % (wrong ID there: 0, not found: 24), median centre shift 6.2 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.99 mm, max rotation 0.28 deg -> stable.
