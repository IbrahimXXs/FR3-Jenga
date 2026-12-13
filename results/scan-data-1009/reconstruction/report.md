# Tower reconstruction

Tower yaw -42.83 deg, centre (373.8, -9.8) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.01 mm, std 1.12 mm, max 2.24 mm (51 blocks)
* reprojection error per block (px): median 0.94, max 2.27
* height residual to the 30 mm layer lattice: 0.86 mm rms; max tilt 2.18 deg
* neighbour gap inside layers: {'mean': 0.8886906537235154, 'std': 2.2154010804806696, 'min': -6.929906343538357}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 0.99 mm, 90th percentile 1.59 mm, yaw median 0.19 deg (52 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 51, 'medium': 1, 'low': 2}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 151.14 mm
* hand-eye correction found by the joint fit: [1.66, -2.08, -5.63] mm, 0.63 deg
* layer height from the fit: 31.09 mm; lattice offset from the table: +1.07 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 1.15 / max 2.66 mm, 37 blocks pushed apart by up to 4.55 mm
* twin fidelity: of 402 real marker detections (all views) the twin shows the same ID in the same place for 95.8 % (wrong ID there: 0, not found: 17), median centre shift 6.4 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.13 deg -> stable.
