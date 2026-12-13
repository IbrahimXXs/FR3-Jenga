# Reproducibility checklist

ROB8501 Final Project, Group 4: Towards Autonomous Jenga Manipulation.
Commands are run from the repository root in the `fr-jenga` conda environment. The commands themselves are in
the [README](../README.md); the logs they read are indexed in [EXPERIMENT_LOGS.md](EXPERIMENT_LOGS.md).

## Code and version

- [x] **Code is public in one repository.** https://github.com/IbrahimXXs/FR3-Jenga
- [x] **Submitted version is identified.** Branch `main`, tag `rob8501-final`. The development history is on
  branch `franka-fr3-control`.
- [x] **Our code is separated from third-party code.** Third-party packages are installed from pinned
  versions; the only vendored asset is the MuJoCo Menagerie robot model, cloned at a pinned commit into
  `vendor/` by `scripts/setup.sh`. The list is in the README under "Third-party code and assets".
- [x] **No external dataset and no pretrained model.** All data were collected on our robot.

## Environment

- [x] **Dependencies are pinned.** `environment.yml` (Python 3.11) installs `requirements-lock.txt`
  (MuJoCo 3.13.0, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2, opencv-contrib-python 4.14.0.94, and on Linux
  x86_64 OMPL 2.0.1, pylibfranka 0.21.3, franky-control 2.0.0, pyrealsense2 2.59.1) and the package itself
  (`pyproject.toml`).
- [x] **The robot model is pinned.** `vendor-revisions.json`: MuJoCo Menagerie commit
  `822c2d8f877dd166c5b7d3c9f7e3c3b6589473b7` (`franka_fr3`, `franka_emika_panda`).
- [ ] **One package is not pinned.** The CMA-ES fit imports `cma`, which is not in the lock file. Install it
  with `pip install cma`. A different `cma` version may change the search path of the fit, not the stored
  results.
- [x] **One-command install.** `bash scripts/setup.sh`, then `conda activate fr-jenga`.
- [x] **Platform stated.** Simulator, twin rollouts and analysis: Linux and macOS. Planning with OMPL, camera
  and robot code: Linux x86_64.

## Configuration

- [x] **The real cell is one file.** `configs/survey-real.json`: block size (152 x 50 x 30.5 mm) and mass
  (0.155 kg), tower pose, robot base, camera mount, sticker size and dictionary, walls, and the tool stand.
- [x] **Decision limits are command-line options with logged defaults.** `scripts/two_step_loop.py`:
  `--go-collapse 0.2`, `--go-tip 0.2`, `--go-place 0.35`, `--go-slip 0.35`, `--go-move 25`, `--surprise 25`,
  `--probe-mm 10`, `--forecast-particles 4`.
- [x] **Control limits are constants in one module.** `src/fr_jenga/dual.py`: 1 kHz period, tracking-error
  abort at 0.08 rad, start tolerance 0.025 rad, collision thresholds, guard timing.
- [x] **Simulator configurations are in `configs/`.** Single block, stack, tower, FR3, episode, benchmark and
  information pilots, survey.

## Calibration files

- [x] **Camera.** `camera/calibration/intrinsics.json`, `handeye.json` (with `handeye_samples.npz`),
  `board_scale.json`, `reconstruction_globals.json`.
- [x] **Tool socket.** `results/tool-view/socket_marker_reference.json`, `pickup_pose_socket.json`.
- [x] **Digital twin.** The fit on the 69 calibration pushes: `results/calibration/fit/fit_position_all/best.json`.
  The fixed model every session starts from: `results/calibration/base_model/belief.json` (16 particles). A
  session updates only its own copy, `results/extraction/<session>/belief.json`.
- [x] **Calibration order of the blocks.** `results/calibration/states/state_170.json`: the place of each
  numbered block in a full build. Block masses were not weighed individually; the twin uses 0.155 kg for
  every block (`results/calibration/block_masses_template.csv` is the template for measured values).

## Data and logs

- [x] **All logs behind the reported numbers are in the repository**, under `results/` (about 340 MB):
  - calibration pushes and probe strokes: `results/calibration/runs/` (209 folders, about 10 MB);
  - reconstructed tower states: `results/calibration/states/` (249 files, about 8 MB);
  - twin fits and their logs: `results/calibration/fit/`, `results/calibration/fit_*.log`;
  - extraction sessions: `results/extraction/` (about 8 MB);
  - scan datasets: `results/scan-data-*/` (103 folders: view poses, hand-eye correction, reconstruction).
- [ ] **Raw camera frames of the scans and the session recordings are not in the repository** (size). The scan
  folders keep the joint angles of every view and the reconstruction result, so a reconstruction is stored
  but cannot be recomputed from the repository alone; `.gitignore` lists what is left out.
- [x] **Derived tables are regenerated, not edited by hand.** `python scripts/summarize_sessions.py` writes
  `submission/results/summary.json` and the CSV files.

## Randomness

- [x] **Belief.** The 16 particles are generated with seed 1 (`Belief.from_fit(..., seed=1)`); the stored
  base model is the file that is actually used.
- [x] **Loop.** The particle picks of the forecasts use `np.random.default_rng(1)`.
- [x] **Layer draw of the layer-first run.** Fixed with `--layer-seed N`. By default the seed comes from the
  clock; every drawn layer is written to `run.log`, so the sequence of a logged session is known.
- [x] **Twin fit.** `scripts/calibration_fit_cma.py --seed 1` (default).
- [x] **Simulated baselines.** `scripts/sim_policy_baselines.py --seed 1` (default) sets the shuffled truths
  and the particle picks.
- [x] **Planner.** OMPL is seeded once per process before its first use (`src/fr_jenga/planner.py`).
  Planned paths can still differ between runs; every path is validated before execution.

## Commands and expected outputs

- [x] **Every reported number has a command and an output file.** See the README table "Reproducing the
  reported results".
- [x] **Real-robot numbers reproduce exactly from the logs.** `scripts/summarize_sessions.py` is
  deterministic: 40 probes, 29 GO, 11 NO-GO, 29 blocks restacked, 0 collapses, cycle medians 26.58 and
  15.42 min, selection medians 576 s and 137.5 s, held-out force error 3.80 N and 0.83 N.
- [x] **Twin fit from the raw pushes.** Run on the same 69 pushes with `--only` (README). Expected: 58
  training and 11 held-out pushes, 43 parameters; held-out force error near 0.83 N. The stored log is
  `results/calibration/fit_position_holdout.log`. The optimizer is stochastic in its sampling but seeded;
  small differences in the last digit can come from the `cma` version.
- [x] **Simulated baselines.** Deterministic given the seed and the cached rollouts in
  `results/sim_baselines/state_231/rollouts.jsonl`; a fresh run recomputes the rollouts.
- [x] **Simulator evidence carries its own provenance.** `docs/evidence/*/manifest.json` records source
  hashes, package versions, commands and exit codes of the published validation and pilot runs.

## Runtime

| Task | Time |
| --- | --- |
| `scripts/summarize_sessions.py` | seconds |
| One imagined two-step rollout in the twin | about 20 s for a block near the top, about 2 min near the bottom, on one core |
| Simulated policy baselines (24 candidates, 15 parameter sets) | about 1.5 h on 8 cores |
| Twin fit, 30 generations of 14 candidates on 69 pushes | a few hours on 16 cores (the stored log reports 29 s per evaluation of all pushes) |
| `fr-jenga survey` | about 20 s on 32 cores |
| `fr-jenga push-study --placement ...` | about 15 min on 32 cores |
| One block on the robot | 26.6 min (normal run), 15.4 min (layer-first run), medians |

## Hardware

- [x] **Described.** Franka FR3 (system 5.10) with Franka Hand over FCI; Intel RealSense D405 on the hand;
  push tool in a fixed socket with marker 200; 54 blocks with 108 ArUco stickers; Linux x86_64 control PC with
  real-time permission. See the README "Requirements" and `franka/README.md`.
- [x] **Preconditions of a run are listed.** README, "Run on the robot".
- [x] **The role of people is stated.** A supervising operator starts and pauses a session, keeps the stop
  button at hand, and checks before a run that the wrist-camera cable has no slack.

## Known sources of variation on hardware

A new session on the robot is a new sample. The following change its outcome:

- **The tower build.** Which block of a layer carries the load depends on tenths of a millimetre of
  thickness and on how the blocks were set down. The blocks must be stacked in the calibration order;
  `--new-tower` checks it.
- **Block wear.** Friction and thickness drift with handling.
- **Hand temperature.** The gripper warms up while it holds the tool; a block starts only at 50 °C or less,
  so a warm hand adds waiting time.
- **Load on the control PC.** Other jobs on the machine delay the 1 kHz loop and cause timing reflexes. The
  loop waits for a quiet machine before a robot phase and retries after a reflex, which adds time.
- **The wrist-camera cable.** A slack cable can touch the stacked blocks, and a strained one can drop the
  camera off the bus. Route it with care before a run.
- **Planner sampling.** Free-space paths differ between runs; the checked path is the one executed.
- **The layer draw** of the layer-first run, unless `--layer-seed` is given.

## What cannot be reproduced without the robot

- New scans, probes and extractions. The logged ones can be re-analysed and their probes replayed in the twin.
- The tower reconstructions from raw frames (the frames are not tracked; the reconstructed states are).
- The force traces of new pushes; the 69 calibration pushes are stored with their joint paths and forces.
- The demonstration video footage.

Everything else in the report (decision counts, cycle times, twin fit errors, simulated baselines, simulator
validation, figures) can be regenerated on a laptop from this repository.
