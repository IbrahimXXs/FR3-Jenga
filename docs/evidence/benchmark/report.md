# Candidate-removal simulation pilot

Simulation pilot; variation is explicit but uncalibrated. Fixed FR3 mounting, six-layer tower, no outcome-based selection.

Commit: `423eac1c89977ee9b134c5e380895d2a2a6720f2`; dirty worktree: `True`. The manifest records the exact source hashes and complete environment versions.

Assemblies: 20/20 completed from 20 attempts. Initialization rejected 0 (0.0%); insufficient reachable candidates rejected 0.

Trials: 120; successful full removals: 0; collapses: 9.

| Termination | Count |
| --- | ---: |
| collapse | 9 |
| collision_abort | 28 |
| disturbance_abort | 51 |
| force_limited_abort | 32 |

| Target | Trials | Successes | Collapses | Mean peak force (N) | Mean peak neighbor motion (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| block_00_0:-x | 20 | 0 | 0 | 1.0878 | 25.2506 |
| block_00_1:-x | 20 | 0 | 0 | 1.2280 | 25.2004 |
| block_02_0:-x | 20 | 0 | 0 | 0.7303 | 0.5250 |
| block_02_1:-x | 20 | 0 | 9 | 0.8773 | 75.7610 |
| block_04_0:-x | 20 | 0 | 0 | 0.4290 | 0.0799 |
| block_04_1:-x | 20 | 0 | 0 | 0.8918 | 0.8021 |

Every candidate starts from the same saved integration and controller state for its assembly. The trial records include snapshot hashes, motion/force outcomes, runtime, and rejection details. `assemblies.jsonl` records every attempted assembly, all sampled block properties, friction truth, initialization gates and geometric candidate decisions. The fixed library includes blocks with different numbers of layers above them.

Variation is a deliberately specified synthetic pilot distribution, not measured manufacturing variation. This does not establish real-block calibration or continuous collision certification.

## Interpretation and reproducibility

Environment: Python 3.11.16, MuJoCo 3.13.0, NumPy 2.4.6. The collection used six isolated worker processes.

The pilot recorded **0 successful removals in 120 trials**. These results describe failure modes under the prescribed action library; they do not demonstrate that a preferred action, uncertainty model, or probe improves successful removal. No candidate was selected or retuned using its removal outcome.

Initialization acceptance was **20/20 attempted assemblies** (0 rejections, 0%); there were no assemblies rejected for too few reachable candidates. Each assembly contributed six end-face approaches at layers 0, 2 and 4, with five, three and one layers above them respectively. All trials used the same fixed robot-base and tower poses.

Explicit synthetic standard deviations were 1/1/0.5 micrometres in block dimensions, 1 gram in mass, 2 micrometres in spacing, 1/1/0 micrometres in assembly position, and 0.00001 radians in yaw. Sliding friction was drawn independently from [0.2, 0.65] for block–block and block–table pairs and [0.15, 0.45] for block–tool pairs. These are deliberately small geometry variations and broad friction variations, not measured manufacturing tolerances.

The versioned [assembly records](assemblies.jsonl) include all sampled block properties, true pair coefficients and initialization/feasibility decisions. The [trial records](trials.jsonl) include every failure, snapshot hash, physical outcome, force, disturbance and runtime. [Publication checks](publication.json) verify all 120 comparisons, variation, mounting and terminal world status.

Provenance note: `information.py` is unrelated to this benchmark and is never imported by it. Its inference protocol changed during collection; the [exact launch version](unused_module_at_launch/information.py.txt) is retained to account for its older hash in the original manifest. Every benchmark and physics dependency kept its launch hash. The recorded Git hash is the base commit with a dirty worktree; exact source hashes identify the tested working sources.

Reproduce with `python scripts/benchmark_candidates.py --config configs/benchmark-pilot.json --workers 6 --output results/benchmark-pilot-new`. Use a fresh output directory, or `--resume` with unchanged source and configuration.
