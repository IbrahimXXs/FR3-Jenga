# FR3 contact experiment

`fr-jenga run --scene single --robot --output results/fr3-single` replaces the
one-axis rail with the cloned Menagerie Franka FR3. Add `--viewer` for live view.
The same blue capsule is rigidly attached to link 7 through a physical 100 mm
drop fixture. The fixture leaves the wrist above the table when probing the
lowest layer. The robot stands on a fixed pedestal configured in world coordinates.
`robot_base_position` defaults to `[-0.7605, 0, 0.4]` m and
`robot_base_quaternion` to `[1, 0, 0, 0]` (wxyz). Selecting another target, slot,
or approach face does not move or rotate the base. Configure these independently
from `tower_xy`, `tower_yaw`, and `table_top` in the scene configuration.
The arm, fixture, shaft, table and blocks all retain collision geometry. Assets
are loaded from `vendor/mujoco_menagerie/franka_fr3`; exported scene XML uses
absolute mesh paths, so keep that clone when replaying a saved run.

The runner starts from an inverse-kinematics solution at time zero, before
settling or recording the action. It rejects unreachable and penetrating initial
robot poses. It then controls the seven dynamic joints through torque motors;
it never assigns robot or block positions during a rollout. This is a contact
experiment with initialized reachability. `World.reset()` initializes once at
the canonical bottom-center standoff; that commissioning pose must be reachable
for the configured world. Subsequent actions use dynamic joint transits and
never rebind or assign robot qpos. The selected action cannot relocate the base.

`check_trajectory()` and `World.valid_candidates()` test the actual current arm
pose, a sampled approach, the complete requested stroke, and withdrawal on a
copy of simulator state. IK solves are limited by the robot's joints. Joint
interpolants are checked at at most 0.02 rad and 3 mm collision-geometry-center
motion; Cartesian stroke samples are at most 2.5 mm apart. Only shaft/target
contact is permitted during contact motion, while wrist, bracket, other-block,
table and self collisions cause rejection. These discrete checks against current
block poses are a conservative filter, not a collision-free motion planner or
a guarantee for moving contact geometry. Runtime unexpected-contact checks are
also active. The opposite +x face is unreachable from the default left mount.

The controller uses Cartesian impedance, joint bias-force compensation and a
weak projected posture spring. Axial/transverse stiffnesses are 450/1100 N/m,
translation damping is 55 N s/m, and the commanded translation-force vector is
limited in Euclidean norm to the action's force limit. Orientation stiffness and
damping are 45 N m/rad and 5 N m s/rad, with each moment component limited to
4 N m. Free-space transits use bounded joint torque control (100 N m/rad position
gain, 18 N m s/rad damping) and stop on unexpected contact. The Cartesian force
cap applies to contact primitives, not a claim of force-limited free-space joint
transit. Joint motors retain the Menagerie joint torque limits (87 N m for joints
1–4; 12 N m for joints 5–7).

The imported position servos are replaced, and dry joint friction is set to
zero to represent ideal friction compensation. Menagerie link inertias and
viscous joint damping remain. This assumption is recorded in scene metadata;
the model is not a calibrated robot force controller. Restoring the original
dry joint friction without compensating it overwhelms low tool forces.

Commanded translation force and measured contact force are different quantities.
Gravity compensation, orientation torque, inertia and transient contact can
produce measured peaks above the requested translation-force limit. The shared
runner monitors capsule and fixture contacts for force and unintended collisions, logs those
forces separately from the commanded axial effort, withdraws, and simulates
settling. `actuator_effort_N` means the commanded Cartesian force projected onto
the pushing axis in FR3 mode; it is not a joint torque or a wrist sensor reading.

The updated fixed-world validation is in `results/world-validation/report.md`.
It checks identical base poses across targets/faces and physical
probe → withdraw → retarget → probe with retained first-block displacement.
The earlier top-face FR3 success used action-dependent mounting and does not
establish reachability from the current fixed base. Stack/tower actions can fail
or move neighbors; the runner retains those outcomes rather than forcing a
successful removal. Upright neighbor translation beyond the allowed distance
produces `disturbance_abort`; falling or tilting produces `collapse`.
