# FR-Jenga contact experiments

MuJoCo experiments for repeatable force and motion measurements, starting with
one block and a physical pusher, then a small stack and a 54-block tower. The same
action pipeline also drives a physical tool attached to the Menagerie Franka FR3.
This is a simulation milestone; the nominal wood/contact/controller parameters
have not been calibrated against real blocks.

## Run

The `fr-jenga` Miniconda environment and sparse Menagerie clone are installed in
this workspace. From this directory:

```bash
conda activate fr-jenga
fr-jenga run --config configs/single.json --viewer
fr-jenga run --scene single --probe-only
fr-jenga run --scene single --max-travel 0.02
fr-jenga run --config configs/stack.json --viewer
fr-jenga run --config configs/tower.json --probe-only --viewer
fr-jenga run --config configs/fr3.json --viewer
fr-jenga episode --config configs/episode.json
```

Omit `--viewer` for faster headless simulation. Each run creates a fresh timestamped
directory in `results/`; `--output results/my-trial` selects a directory explicitly.
Existing trial artifacts are protected from overwrite. A valid unsuccessful
experiment returns exit code 0; numerical failure or invalid setup returns 2.

For a new installation with Miniconda and Git available:

```bash
bash scripts/setup.sh
conda activate fr-jenga
```

`environment.yml` and `requirements-lock.txt` pin the tested Python packages.
`vendor-revisions.json` pins the Menagerie commit. Its original FR3 files and
Apache-2.0 license remain under `vendor/mujoco_menagerie/franka_fr3/`.

## Real FR3

`franka/` holds read-only and tiny-motion examples for the physical robot (franky,
pylibfranka, torque control; panda-python is installed but Panda-only; franka_ros2 is built in `~/franka_ros2_ws`). See
[franka/README.md](franka/README.md) before moving anything.

## Real camera, calibration and roadmap

`camera/` has the D405 tools (printable A4 ChArUco board, hand-eye calibration, live tower-placement overlay, real-tower marker check); see [camera/README.md](camera/README.md). The plan for the perceive-reconstruct-calibrate-imagine-extract pipeline is in [docs/roadmap.md](docs/roadmap.md).

## Wrist-camera survey

`fr-jenga survey` plans FR3 viewpoints from which a flange-mounted camera reads the ArUco
markers of the real 152 x 50 x 30 mm, 54-block tower. See [docs/survey.md](docs/survey.md).
`fr-jenga push-study` checks every full push (reach, manipulability, physics) and finds the best
tower placement: [docs/push-study.md](docs/push-study.md).

## Scenes and actions

Each block is an independent rigid body with a free joint. A stack has three
blocks per layer with alternating long-axis orientation. `--scene stack --layers 3`
creates nine blocks; `--scene tower` always creates 18 layers and 54 blocks.
Names are `block_LL_S`, with zero-based layer `LL` and slot `S` in `0,1,2`.
The single-block fixture uses `block_00_1`. Orange marks the target; blue is the tool.

All settings and logs use meters, kilograms, seconds, newtons, and radians.
Defaults are 0.075 × 0.025 × 0.015 m, 0.015 kg per block, and 0.0002 m lateral gaps.
The table top is at world z = 0.4 m. Nominal geometry has no randomized variation.
`tower_xy` and `tower_yaw` configure the fixed assembly pose. The FR3's fixed
`robot_base_position` and `robot_base_quaternion` are independent world-frame
settings; choosing another target, slot, or face never relocates its base.

| Action setting | Meaning |
| --- | --- |
| `target` | Block name, e.g. `block_08_1` |
| `side` | Nominal tower-local face; with zero tower yaw, `-x` pushes toward +x |
| `speed` | Reference speed in m/s |
| `max_travel` | Maximum commanded forward tool travel after first contact, in m |
| `force_limit` | Bounded actuator/Cartesian force command in N |
| `probe_travel` | Initial bounded contact probe, default 0.001 m |
| `probe_only` | Withdraw after the probe instead of continuing |
| `timeout` | Approach + probe + push budget; withdrawal and settling have separate time |
| `settle_time` | Simulated settling after withdrawal, default 2 s |

Use `--side=-x` syntax for a negative face. Even layers accept x faces and odd
layers y faces. Only longitudinal end-face pushing is implemented. Defaults use
0.01 m/s for simulation debugging. For a slower bounded test:

```bash
fr-jenga run --scene single --probe-only --speed 0.002 --force-limit 0.2 --timeout 90
fr-jenga run --scene stack --layers 4 --target block_01_1 --side=-y --probe-only
fr-jenga run --config configs/fixed-world.json --viewer
```

These are simulation settings, not real-robot operating limits. Arbitrary targets
need not remove successfully: contact can drag adjacent layers, hit the force
limit, or destabilize the stack. This environment records those outcomes.

## Persistent episodes

`World` owns one model and one simulator state. `Experiment` remains the recorder
for a single action. Only `World.reset()` constructs and settles an assembly;
executing a new primitive never rebuilds it or restores an earlier state.

```python
from fr_jenga.config import ActionConfig, SceneConfig
from fr_jenga.world import World, Primitive

world = World(robot=True)
initialization = world.reset(SceneConfig(scene="stack"))
assert initialization["accepted"]

candidates = world.valid_candidates(
    ActionConfig(probe_only=True), targets=["block_00_0", "block_00_1"]
)
world.execute(Primitive("probe", ActionConfig(target="block_00_0")))
measurements = world.observe()
post_probe = world.save_state()
world.execute(Primitive("withdraw"))
world.execute(Primitive("probe", ActionConfig(target="block_00_1")))
# The first probe's block displacement remains in this same world.
```

| Operation | Behavior |
| --- | --- |
| `reset(scene_config)` | Build one fixed world, initialize the robot once, and require a stable tower |
| `observe(visible_blocks=...)` | Return copied pose/encoder/tool-force measurements, with an explicitly idealized sensor model |
| `execute(Primitive("probe", action))` | Approach and probe, then hold at the probe endpoint |
| `execute(Primitive("push", action))` | Approach, probe, push, withdraw, and settle |
| `execute(Primitive("withdraw"))` | Withdraw using the previous tool frame and controller context, then settle |
| `save_state()` / `restore_state(state)` | Explicit controlled-comparison snapshots, between primitives |
| `valid_candidates(template, targets=...)` | List remaining blocks and feasible end-face approaches without changing physics |

For compatibility, `execute(ActionConfig(...))` runs the complete old action
including withdrawal. A new push currently returns physically to the target's
updated standoff before approaching again; it does not rewind the tower or the
tool. Removed blocks remain physical bodies but are excluded from future target
selection and remaining-tower collapse tests.

Snapshots contain MuJoCo's full `mjSTATE_INTEGRATION` inputs, including controls,
warm-start, activation/history and applied forces, plus controller state, action
context, actuator limits, diagnostics, remaining targets and episode history.
They also retain the settled episode reference, motion peaks and failure history.
They are in-memory checkpoints for the same reset/model. Pose playback files are
not continuation snapshots. `restore_state(post_probe)` is an explicit alternative-
action comparison operation; ordinary executed episodes never call it automatically.
No mid-primitive pause/resume or portable checkpoint file format is implemented.

The FR3 feasibility filter checks a sampled joint approach, the requested contact
stroke, and withdrawal using copied simulator data. It rejects unreachable poses,
joint limits, and unintended robot/tool collisions; only the shaft's intended
target contact is allowed during the stroke. Checked transits are executed through
dynamic torque control. The filter uses current block poses, so it is conservative
and does not certify continuous collision freedom or predict post-contact geometry.
Execution also monitors unexpected robot/tool contact. The one-axis rail remains
a fixed fixture: its candidate set excludes other slots, layers, and opposite faces.

Tower collapse and disturbance are monitored throughout transit as well as contact,
withdrawal and settling. Each action measures motion from **before transit**;
the episode also retains its original settled reference. Transit checks every
remaining block, including the upcoming target. Episode peaks and per-block
displacements are available in `observe()["episode"]` and action summaries.
Resetting the next action's recorder cannot erase earlier motion or failures.

Collision, collapse, disturbance, numerical failure, failed transit and incomplete
withdrawal require recovery before another action. The failure journal preserves
all failure types; a withdrawal timeout cannot replace a collision. Summaries
record `withdrawal_status` and `withdrawal_complete` independently. Recovery means
resetting the assembly or explicitly restoring a known valid comparison snapshot.

`ready` means that no latched episode failure blocks a primitive. It does not
certify a new stability window after every primitive. In particular, an ordinary
action timeout after completed withdrawal can leave the world ready even when
the final velocity check reports `settled=False`; inspect that field when a
subsequent experiment requires a stationary assembly. The initial stability gate
is run by `reset()`.

Run the explicit two-target FR3 sequence from the example with
`fr-jenga episode --config configs/episode.json`. It saves initialization evidence,
per-primitive traces and an episode summary. The offline comparisons below do not
change the episode controller into an autonomous planner.

## Contact and completion

The rail experiment uses a finite-mass capsule on a translational joint and a
force-bounded motor. A configurable spring/damper controller supplies compliance
(`rail_stiffness` = 400 N/m, `rail_damping` = 8 N·s/m). There are no teleported
blocks, welded targets, motion scripts on blocks, or kinematic collision tools.
The FR3 mode replaces the rail with seven torque-controlled robot joints; see
[the FR3 assumptions and controller](docs/fr3.md).

Contact pairs explicitly define `block_block_friction`, `block_table_friction`
and `block_tool_friction`; changing a pair cannot be masked by another material's
larger geometry coefficient. The tool default is therefore actually 0.3 against
blocks, even when block–block sliding friction is 0.4. Each triple is sliding,
torsional and rolling friction. Default contact dimension 4 activates sliding
and torsional friction; rolling requires dimension 6. Legacy `block_friction`,
`table_friction` and `pusher_friction` aliases map to those effective pairs.
See [contact parameters and physical sensitivity tests](docs/contact_parameters.md).

Initial settling requires every block to remain below velocity and pose-change
thresholds over a continuous 0.25 s window, with a 5 s maximum wait. Defaults are
1 mm/s linear speed, 0.01 rad/s angular speed, 0.05 mm position change and 0.001 rad
orientation change. The baseline is accepted only after this gate passes, and
settling motion is kept separate from action peaks. Rejected assemblies never
enter approach and are recorded as `initialization_rejected`; numerical problems
during settling retain `termination_phase="initialization"`.

The sequence is initial settling → approach → physical contact detection → short
probe → continued push → withdrawal → settling. Contact resistance comes from
MuJoCo contact forces on the tool, transformed into the world frame. It is logged
separately from actuator commands. Inertia and contact dynamics can produce brief
measured force peaks above the commanded force cap. Sustained measured resistance
or saturation while contacting an object causes a force-limited abort after 50 ms.
This signal is simulation ground truth, not an emulation of a calibrated FR3 wrist
wrench estimator.

Full removal requires the target's entire projected box to clear the settled
tower footprint by 2 mm and have no target/neighbor contact. The single-block
fixture uses its original footprint as the extraction gate. Clearance is checked
again after withdrawal and settling. A 20 mm protrusion is a partial push.

| Outcome | Definition |
| --- | --- |
| `successful_removal` | Full clearance survives withdrawal; all blocks settle |
| `force_limited_abort` | Sustained contact resistance or actuator saturation |
| `timeout` | Active budget or successful-removal settling check fails |
| `withdrawal_timeout` | Tool fails to return; recovery required even without another failure |
| `transit_failed` | Transit exceeds its budget; recovery required |
| `collapse` | A non-target block drops > max(8 mm, 0.6 block height) or tilts >25° |
| `numerical_failure` | Nonfinite state, a MuJoCo warning, or automatic simulation reset |
| `probe_complete` | Requested bounded probe ends; no removal claimed |
| `travel_limit` | Maximum commanded travel reached before full clearance |
| `disturbance_abort` | A non-target block translates horizontally >25 mm |
| `no_contact` | Approach search ends without target contact |
| `initialization_rejected` | Assembly is unstable, collapsed, or initially nonfinite; no action starts |
| `trajectory_rejected` | Candidate approach, stroke, or withdrawal is unreachable or colliding |
| `collision_abort` | Unexpected robot/tool contact detected during physical execution |
| `withdrawal_complete` | Explicit withdrawal primitive finishes |

Motion thresholds use both the per-action and settled episode references. The
active target is excluded during contact actions; transit checks all remaining
blocks. Episode checks are deliberately cumulative: even a previously probed block
can prevent a later action if its displacement exceeds the tower threshold.
Final settling requires each block's linear speed <0.01 m/s
and angular speed <0.2 rad/s. These are explicit initial benchmark definitions,
not calibrated physical failure criteria. Finite-state aborts still simulate
withdrawal and settling; a later collapse overrides the earlier action outcome.
All failures and their phases remain in `failure_events`; numerical failure has
highest priority, followed by collapse, collision, disturbance and incomplete
withdrawal. Numerical failures stop stepping immediately.

## Logs and visualization

Each trial contains:

- `summary.json`: final/action stopping reasons, failure history, withdrawal status,
  action and episode peaks, transit measurements, settings, success.
- `trace.csv`: 100 Hz tool pose, force, target displacement, command, stage, and
  individual neighboring-block displacements. Event transitions are also sampled.
- `states.npz`: sampled qpos/qvel, actuator controls, and every block's pose.
- `scene.xml`: exact compiled-input geometry, including the FR3 when selected.
- `metadata.json`: units, versions, Menagerie revision, geometry, and definitions.
- `source.zip`: Python source and package pins, with SHA-256 hashes in metadata.
- `trace.png`: force, target/tool travel, and neighboring-block motion versus time.

Peak forces and threshold checks run at every physics step (default 1 kHz), not
only at trace sampling times. FR3 XML uses absolute mesh paths to the pinned clone.
Keep the clone available for replay, or update paths when moving an artifact.

```bash
fr-jenga replay results/my-trial --speed 2
MUJOCO_GL=egl fr-jenga render results/my-trial --time 5
```

Replay displays saved physics states; it does not execute a new interaction.
`MUJOCO_GL=egl` is useful for PNG rendering on headless Linux systems with EGL.

## Measurements and validation

Pass a JSON `--config` with `scene`, `action`, and optional `robot` sections.
The dataclasses in [config.py](src/fr_jenga/config.py) define all fields; explicit
CLI options override the file. [measurements.template.json](configs/measurements.template.json)
shows per-block dimension, mass, and assembly-pose overrides. Its values are nominal
placeholders, not measurements.

Seeded `dimension_std`, `mass_std`, `spacing_std`, `position_std`, and `yaw_std`
are opt-in. Sampled layer heights account for block thickness; large independent
pose perturbations can still create interpenetration or an unstable assembly.
Use measured ranges, inspect initial settling, and reject unsuitable assemblies.
Friction, contact compliance, timestep, and solver settings are configurable.

```bash
pytest -q
python scripts/validate.py --output results/new-validation --include-fr3
python scripts/validate_world.py --output results/new-world-validation
python scripts/publish_validation.py
```

The tests include collision-disabled negative controls, repeatable force/motion,
all stopping categories, full removal, stable tower settling, and physical FR3
motion. The validation runner saves representative traces and a 1 ms / 0.5 ms
timestep comparison. See [validation notes](docs/validation.md) and the repository's
[compact validation evidence](docs/evidence/validation/summary.md). The publisher
records the base commit, exact working-tree source hashes, versions, command
transcripts and individual checks. Full generated trajectories remain local under
`results/`. Numerical repeatability alone does not establish
real-world force accuracy or contact-force convergence.

## Candidate and information pilots

```bash
python scripts/benchmark_candidates.py --workers 6 --output results/candidate-run
python scripts/compare_information.py --output results/information-run
```

The candidate pilot specifies 20 accepted six-layer assemblies and six reachable
full-removal candidates per assembly, including interior slots with different
overlying loads. Geometry, mass, assembly pose and friction vary explicitly; the
distribution is synthetic and has not been fitted to real blocks. Every candidate
starts from the same saved assembly, and every rejected initialization is counted.

The information comparison ranks candidates using a nominal model, five friction
hypotheses, and a separate evaluation-only oracle. A prescribed physical probe is
then retained in both comparison branches. One updates hypothesis weights from
force/displacement measurements; the other keeps the prior. This separates the
effect of using observations from the probe's physical effect.

See [benchmark protocol](docs/benchmark.md), [candidate results](docs/evidence/benchmark/report.md)
and [information results](docs/evidence/information/report.md). These are controlled
simulation comparisons, with known geometry/mass and ideal full-state observation;
they do not establish real-world force accuracy or justify adaptive probing by
themselves.

The implementation follows the contact-first scope in your request. The attached
12-week research plan is background; planners, real hardware control, perception,
and paper claims are outside this initial simulator milestone.

Sources: [Menagerie FR3](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3),
[MuJoCo modeling and contact parameters](https://mujoco.readthedocs.io/en/stable/modeling.html),
[MuJoCo Python interface](https://mujoco.readthedocs.io/en/stable/python.html).
