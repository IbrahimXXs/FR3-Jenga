# Tower reconstruction

Tower yaw 129.16 deg, centre (588.7, -3.3) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.52 mm, std 1.47 mm, max 4.68 mm (53 blocks)
* reprojection error per block (px): median 1.54, max 3.70
* height residual to the 30 mm layer lattice: 1.19 mm rms; max tilt 2.28 deg
* neighbour gap inside layers: {'mean': 1.053804497769252, 'std': 1.8415232515921447, 'min': -3.3143854831855015}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.65 mm, 90th percentile 3.13 mm, yaw median 0.56 deg (54 blocks); blocks differing by more than 5 mm: [17, 50]
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.92 mm (assumed 20.0 mm, scale 0.946); block length 154.03 mm
* hand-eye correction found by the joint fit: [0.01, -0.81, -6.44] mm, 0.69 deg
* layer height from the fit: 30.92 mm; lattice offset from the table: +5.82 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 5.71 / max 8.07 mm, 36 blocks pushed apart by up to 6.27 mm
* twin fidelity: of 490 real marker detections (all views) the twin shows the same ID in the same place for 85.3 % (wrong ID there: 0, not found: 72), median centre shift 13.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.04 deg -> stable.
