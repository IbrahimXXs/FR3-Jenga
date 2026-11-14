# Tower reconstruction

Tower yaw -42.73 deg, centre (586.8, -10.7) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean -0.02 mm, std 1.18 mm, max 2.76 mm (54 blocks)
* reprojection error per block (px): median 1.43, max 3.66
* height residual to the 30 mm layer lattice: 0.95 mm rms; max tilt 2.19 deg
* neighbour gap inside layers: {'mean': 1.022646997324018, 'std': 1.5784234081553534, 'min': -3.4554112424768357}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.16 mm, 90th percentile 2.07 mm, yaw median 0.63 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 19.00 mm (assumed 20.0 mm, scale 0.950); block length 152.55 mm
* hand-eye correction found by the joint fit: [1.7, -1.95, -6.7] mm, 0.90 deg
* layer height from the fit: 31.14 mm; lattice offset from the table: +2.24 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.27 / max 4.22 mm, 32 blocks pushed apart by up to 4.05 mm
* twin fidelity: of 678 real marker detections (all views) the twin shows the same ID in the same place for 96.0 % (wrong ID there: 0, not found: 27), median centre shift 5.5 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.02 deg -> stable.
