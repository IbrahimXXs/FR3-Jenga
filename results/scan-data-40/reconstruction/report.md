# Tower reconstruction

Tower yaw 129.14 deg, centre (596.2, -15.8) mm in the robot base frame.
54/54 blocks reconstructed; missing: none.

## Self-consistency (no ground truth needed)

* distance between a block's two sticker centres minus 152 mm: mean +0.09 mm, std 0.93 mm, max 2.59 mm (53 blocks)
* reprojection error per block (px): median 1.52, max 3.54
* height residual to the 30 mm layer lattice: 0.98 mm rms; max tilt 2.54 deg
* neighbour gap inside layers: {'mean': 0.9602219598157189, 'std': 1.6499801550632616, 'min': -3.0788260158000345}
* layer parity agreement (alternating directions): 1.00
* repeatability, two disjoint halves of the views: median 1.34 mm, 90th percentile 2.30 mm, yaw median 0.61 deg (54 blocks); blocks differing by more than 5 mm: none
* block confidence (high: both stickers, >= 4 observations; low: one observation): {'high': 53, 'medium': 1, 'low': 0}
* printed sticker size from the fit: 18.97 mm (assumed 20.0 mm, scale 0.949); block length 152.71 mm
* hand-eye correction found by the joint fit: [1.52, -1.92, -6.66] mm, 0.91 deg
* layer height from the fit: 31.11 mm; lattice offset from the table: +2.45 mm
* twin constraints (blocks on the table-anchored lattice, no overlaps): heights moved median 2.57 / max 4.34 mm, 34 blocks pushed apart by up to 3.77 mm
* twin fidelity: of 655 real marker detections (all views) the twin shows the same ID in the same place for 94.2 % (wrong ID there: 0, not found: 38), median centre shift 5.8 px

## Physical check

MuJoCo, 1.5 s under gravity: max block drift 0.45 mm, max rotation 0.07 deg -> stable.
