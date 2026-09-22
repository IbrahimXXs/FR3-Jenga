# Validation and interpretation

This milestone checks that the simulated experiment is repeatable and that its
reported outcome agrees with the simulated motion. It does not establish that
MuJoCo's force response matches a real Jenga set. The nominal dimensions, mass,
friction, and contact compliance must be replaced or fitted using measurements.

Run the regression checks in the project environment:

```bash
conda run -n fr-jenga pytest -q
conda run -n fr-jenga python scripts/validate.py --output results/new-contact-validation
# Include a fixed-base FR3 removal and tower probe:
conda run -n fr-jenga python scripts/validate.py --include-fr3 --output results/new-fr3-validation
# Fixed poses, pair friction, stability gate and persistent episodes:
conda run -n fr-jenga python scripts/validate_world.py --output results/new-world-validation
```

The validation runner saves the action/scene settings and trajectory for each
experiment, plus a machine-readable report. Keep those files together when
comparing runs. A repeatability comparison uses identical settings and seed on
the same installation. It does not promise bitwise reproducibility across CPU
architectures or MuJoCo versions.

The current reports are [contact validation](../results/validation-v2/report.md)
and [world validation](../results/world-validation/report.md). Earlier reports
under `results/validation/` describe the previous model: they used geometry-mixed
friction, fixed-duration initial settling, and an action-dependent robot mounting.
They remain archived observations, not verification of the present implementation.

The regression checks cover:

- An independent free joint for every block in the single-block, small-stack,
  and 54-block scenes.
- A tower that settles under gravity before any pushing begins.
- Measurable target movement after physical tool contact.
- A bounded probe and a short push that are not labelled full removal.
- Complete removal followed by withdrawal and settling.
- Force-limited termination and timeout.
- Collapse from an unsupported block and numerical failure from a deliberately
  invalid velocity state.
- Repeatability of motion and force under identical conditions.
- Fixed robot mounting across targets/faces and rejection of unreachable or
  colliding approach, push and withdrawal paths.
- Explicit pair friction observed in `data.contact`, with physical sensitivity
  fixtures for block/block, block/table and block/tool sliding.
- Sustained pose-and-velocity stability before action, with unstable assemblies
  recorded as initialization rejection.
- Exact same-installation continuation after integration/controller snapshots,
  and live probe effects retained across withdrawal and another target.

The time-step comparison repeats the same single-block action at 1 ms and
0.5 ms. Compare final target displacement, peak force, and force impulse.
Peak contact force can change sharply with contact timing, so the report keeps
the raw results rather than interpreting a close displacement match as proof
of force convergence. The runner also compares the default solver settings
(100 iterations, tolerance 1e-10) with 200 iterations and tolerance 1e-12,
and records the unforced tower at both time steps. A larger real-data study
should also vary friction, geometry, and actuator compliance independently.

The actuator's force cap is not a strict upper bound on instantaneous contact
force: the finite-mass tool can generate a larger collision impulse. The logs
separate motor effort and measured simulated contact force. The runner reports
the peak from every physics step and an approximate force impulse from the
10 ms trace, so narrow force transients can be missed by that impulse estimate.

The one-off rail validation includes extraction of the top-center block of the
54-block tower. Fixed-base FR3 validation uses the reachable bottom face; the arm
is never relocated to make the old top-layer approach feasible. Two rail
challenge cases attempt removal from the top of a small stack and beneath the
tower's top layer. Their actual outcomes are reported without prescribing
success or a particular failure label. The checks still require accepted initial
stability, finite states without warnings, completed withdrawal/settling, and
final clearance for any claimed success.

The world runner additionally saves actual contact coefficients, physical
friction fixture results, accepted/rejected initial assemblies, a snapshot replay
comparison, and a live FR3 sequence changing targets after withdrawal. Snapshot
restoration is explicit and limited to controlled comparisons. The live sequence
has no restore and uses one model and one simulation data instance throughout.
Sampled kinematic feasibility does not predict future displaced blocks or prove
continuous collision freedom; the physical rollout monitors failures separately.

For calibration, first measure block dimensions and masses, table and
block friction, pusher geometry, and the force sensor's offset and bandwidth.
Compare measured and simulated force against tool travel as well as time.
Use repeated trials and reserve some trials for validation after fitting.
Record and report a partially displaced block separately from a removed block;
short travel alone is not an extraction criterion.
