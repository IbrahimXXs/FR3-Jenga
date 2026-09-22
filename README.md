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

## Scenes and actions

Each block is an independent rigid body with a free joint. A stack has three
blocks per layer with alternating long-axis orientation. `--scene stack --layers 3`
creates nine blocks; `--scene tower` always creates 18 layers and 54 blocks.
Names are `block_LL_S`, with zero-based layer `LL` and slot `S` in `0,1,2`.
The single-block fixture uses `block_00_1`. Orange marks the target; blue is the tool.

All settings and logs use meters, kilograms, seconds, newtons, and radians.
Defaults are 0.075 × 0.025 × 0.015 m, 0.015 kg per block, and 0.0002 m lateral gaps.
The table top is at world z = 0.4 m. Nominal geometry has no randomized variation.

| Action setting | Meaning |
| --- | --- |
| `target` | Block name, e.g. `block_08_1` |
| `side` | Approached face: `-x` pushes toward +x, `+y` toward -y |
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
fr-jenga run --scene tower --robot --target block_17_1 --side=-y
```

These are simulation settings, not real-robot operating limits. Arbitrary targets
need not remove successfully: contact can drag adjacent layers, hit the force
limit, or destabilize the stack. This environment records those outcomes.

## Contact and completion

The rail experiment uses a finite-mass capsule on a translational joint and a
force-bounded motor. A configurable spring/damper controller supplies compliance
(`rail_stiffness` = 400 N/m, `rail_damping` = 8 N·s/m). There are no teleported
blocks, welded targets, motion scripts on blocks, or kinematic collision tools.
The FR3 mode replaces the rail with seven torque-controlled robot joints; see
[the FR3 assumptions and controller](docs/fr3.md).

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
| `timeout` | Active budget, withdrawal budget, or successful-removal settling check fails |
| `collapse` | A non-target block drops > max(8 mm, 0.6 block height) or tilts >25° |
| `numerical_failure` | Nonfinite state, a MuJoCo warning, or automatic simulation reset |
| `probe_complete` | Requested bounded probe ends; no removal claimed |
| `travel_limit` | Maximum commanded travel reached before full clearance |
| `disturbance_abort` | A non-target block translates horizontally >25 mm |
| `no_contact` | Approach search ends without target contact |

Motion thresholds use the settled baseline; the target is excluded from collapse
and disturbance tests. Final settling requires each block's linear speed <0.01 m/s
and angular speed <0.2 rad/s. These are explicit initial benchmark definitions,
not calibrated physical failure criteria. Finite-state aborts still simulate
withdrawal and settling; a later collapse overrides the earlier action outcome.
Both outcomes are retained. Numerical failures stop stepping immediately.

## Logs and visualization

Each trial contains:

- `summary.json`: final/action stopping reasons, peaks, events, settings, success.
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
```

The tests include collision-disabled negative controls, repeatable force/motion,
all stopping categories, full removal, stable tower settling, and physical FR3
motion. The validation runner saves representative traces and a 1 ms / 0.5 ms
timestep comparison. See [validation notes](docs/validation.md) and the generated
report under `results/validation/`. Numerical repeatability alone does not establish
real-world force accuracy or contact-force convergence.

The implementation follows the contact-first scope in your request. The attached
12-week research plan is background; planners, real hardware control, perception,
and paper claims are outside this initial simulator milestone.

Sources: [Menagerie FR3](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3),
[MuJoCo modeling and contact parameters](https://mujoco.readthedocs.io/en/stable/modeling.html),
[MuJoCo Python interface](https://mujoco.readthedocs.io/en/stable/python.html).
