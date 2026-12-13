# Tower reconstruction

Tower yaw 130.14 deg, centre (595.0, -14.5) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.06 mm, std 1.03 mm, max 2.57 mm (54 blocks)
* reprojection error per block (px): median 1.49, max 3.55
* height residual to the 30 mm layer lattice: 0.91 mm rms; max tilt 2.50 deg
* neighbour gap inside layers: {'mean': 0.9854625967804707, 'std': 1.5787145515109051, 'min': -3.1610216907434205}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.27 mm, 90th percentile 2.40 mm, yaw median 0.67 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 54, 'medium': 0, 'low': 0}
* printed sticker size from the fit: 18.98 mm (assumed 20.0 mm, scale 0.949); block length 152.74 mm
* hand-eye correction found by the joint fit: [1.5, -1.97, -6.73] mm, 0.91 deg
* layer height from the fit: 31.13 mm; lattice offset from the table: +2.31 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.37 / max 4.18 mm, 34 blocks pushed apart by up to 3.79 mm
* twin fidelity: of 673 real marker detections (all views) the twin shows the same ID in the same place for 94.2 % (wrong ID there: 0, not found: 39), median centre shift 5.7 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.04 deg -> stable.
