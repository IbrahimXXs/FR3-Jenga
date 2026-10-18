# Can the FR3 push every block out, and where should the tower stand?

```bash
conda activate fr-jenga
fr-jenga push-study                                  # placement search + full study (~1 h on 32 cores)
fr-jenga push-study --placement 0.60 0.0 45          # study one tower pose (~15 min)
```

Open `results/push-study/report.html`. It embeds every figure: the placement heat-maps, the recommended
layout, a per-block / per-end-face outcome map for each physics scenario, manipulability maps, MuJoCo
renders of the arm at the start and end of a push, and a per-block table. `pushes.csv` has every number.

## Definitions

* **A push** moves one block along its long axis from one end face until its trailing end has cleared the far
  face of the tower (stroke = removal distance + 6 mm), then withdraws. 54 blocks x 2 ends = 108 pushes.
* **Kinematically feasible**: IK for the fixed horizontal tool pose at every 2.5 mm of the stroke and of the
  withdrawal, no collision between arm, tool, table or any block except the shaft touching the target
  (the same `check_trajectory` as the contact experiments, with the stroke extended to full removal).
* **Manipulability** along the stroke (worst case): Yoshikawa `w = prod(sigma_i)` of the 6x7 tool Jacobian,
  the tool speed along the push per unit joint speed, the largest force along the push before a joint torque
  limit (gravity included), and the closest approach to a joint limit. `force_margin` divides that force by the
  friction force needed to slide the block (`mu` x (2 x its share of the load above + its own weight)).
* **Physical success**: the full push in the dynamic simulation removes the block, no other block moves more than
  25 mm horizontally, tilts over 25 degrees or falls, and the arm withdraws (the repo's existing criteria).

## Findings (tower 152 x 50 x 30 mm, 54 blocks, shaft 200 mm, drop fixture 100 mm)

* **Tool length matters.** With the existing 120 mm shaft *no* full push is possible: the drop fixture, which
  stands 125 mm behind the tip, runs into the upper layers before a 152 mm block clears. Shafts of 160-250 mm
  give 48-51 feasible pushes; 180-200 mm is best.
* **Placement**: tower centre 0.60 m in front of the base, rotated 45 degrees (0.55 m is nearly as good).
  Of 54 coarse and 18 refined placements it has the best mean of blocks pushable, pushes feasible and markers
  readable. Kinematically **51 of 54 blocks** (all but layer 0) can be pushed all the way out, **from one end each**:
  even layers from the -x end, odd layers from the +y end (the two faces that look at the robot). The other end of
  every block is unreachable because the tool would have to approach from behind the tower. Every one of the
  51 feasible pushes has at least a 4x margin between the arm's torque-limited force and the friction force needed
  (median 18x). It also reads all 108 markers with the wrist camera (docs/survey.md).
* **Layer 0 is not reachable** with this fixture: the wrist links hit the table at that height. A longer drop
  (or a bent shaft) would be needed.
* **Physically, almost nothing succeeds.** With the current contact model only the three top-layer blocks (layer 17,
  pushed from +y) are removed in every scenario (nominal friction 0.4, low friction 0.2, stiff arm and stiff
  friction); one more block succeeds in the stiff scenario. Every other push is stopped by the "non-target block moved
  more than 25 mm" check: the tower above the pushed block is dragged along, by about half the block's travel.
  Friction 0.2 versus 0.4 changes nothing, which points at the contact model rather than the loads. The same push
  by an ideal rail pusher moves the block 141 mm with only 8 mm of upper-tower drift, so this verdict depends
  on the simulated arm and friction and is **not** a calibrated prediction for your blocks. It agrees with the
  earlier benchmark pilot (0 removals in 120 trials). Measure real friction before relying on it.

## Assumptions

Tool geometry (shaft 200 mm, 100 mm drop, 5 mm diameter), block mass 0.12 kg, nominal friction and the camera
mount are guesses; replace them with your real values (`--shaft-length`, `scene` settings). Placement ranking
used three IK starts per pose for speed; the final study uses 15, which finds a few more feasible pushes.
The sweep varied distance 0.35-0.75 m and yaw 0-75 degrees on the robot's axis, then lateral offsets of
+-0.1/0.2 m and +-7.5 degrees around the best three. The robot base is at table height and fixed.
