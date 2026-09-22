# FR3 contact experiment

`fr-jenga run --scene single --robot --output results/fr3-single` replaces the
one-axis rail with the cloned Menagerie Franka FR3. Add `--viewer` for live view.
The same blue capsule is rigidly attached to link 7 through a physical 100 mm
drop fixture. The fixture leaves the wrist above the table when probing the
lowest layer. The robot stands on a fixed pedestal behind the approached face.
The arm, fixture, shaft, table and blocks all retain collision geometry. Assets
are loaded from `vendor/mujoco_menagerie/franka_fr3`; exported scene XML uses
absolute mesh paths, so keep that clone when replaying a saved run.

The runner starts from an inverse-kinematics solution at time zero, before
settling or recording the action. It rejects unreachable and penetrating initial
robot poses. It then controls the seven dynamic joints through torque motors;
it never assigns robot or block positions during a rollout. This is a contact
experiment with initialized reachability, not a collision-free transit planner
from a home configuration.

The controller uses Cartesian impedance, joint bias-force compensation and a
weak projected posture spring. Axial/transverse stiffnesses are 450/1100 N/m,
translation damping is 55 N s/m, and the commanded translation-force vector is
limited in Euclidean norm to the action's force limit. Orientation stiffness and
damping are 45 N m/rad and 5 N m s/rad, with each moment component limited to
4 N m. Joint motors retain the Menagerie joint torque limits (87 N m for joints
1–4; 12 N m for joints 5–7).

The imported position servos are replaced, and dry joint friction is set to
zero to represent ideal friction compensation. Menagerie link inertias and
viscous joint damping remain. This assumption is recorded in scene metadata;
the model is not a calibrated robot force controller. Restoring the original
dry joint friction without compensating it overwhelms low tool forces.

Commanded translation force and measured contact force are different quantities.
Gravity compensation, orientation torque, inertia and transient contact can
produce measured peaks above the requested translation-force limit. The shared
runner monitors actual capsule contacts for detection and aborts, logs those
forces separately from the commanded axial effort, withdraws, and simulates
settling. `actuator_effort_N` means the commanded Cartesian force projected onto
the pushing axis in FR3 mode; it is not a joint torque or a wrist sensor reading.

An initial nominal single-block run at 10 mm/s and a 2 N force limit fully
removed the block by approximately 77.4 mm, withdrew and settled, with a peak
tool contact force of approximately 0.20 N. These values are simulation
observations, not measurements from real blocks. Stack/tower actions can fail
or move neighbors; the runner retains those outcomes rather than forcing a
successful removal. Upright neighbor translation beyond the allowed distance
produces `disturbance_abort`; falling or tilting produces `collapse`.
