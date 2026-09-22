# Physics uncertainty and matched-probe pilot

Commit: `423eac1c89977ee9b134c5e380895d2a2a6720f2`; dirty worktree: `True`. Python 3.11.16, MuJoCo 3.13.0, NumPy 2.4.6. Exact source hashes and per-shard configs are in [manifest.json](manifest.json).

3/3 assembly comparisons from 3 attempts; initialization rejected 0 (0.0%).

Nominal and ensemble preferred sets were disjoint in 0/3 assemblies. Completed matched-probe comparisons: 3; observation updates changed the selected removal in 0.

| Assembly | Nominal preferred | Ensemble preferred | Oracle preferred | Ignore probe observations | Update observations | Oracle regret reduction |
| --- | --- | --- | --- | --- | --- | ---: |
| seed1000:assembly_0000 | block_04_1:-x | block_04_1:-x | block_04_1:-x | block_04_1:-x | block_04_1:-x | 0.0000 |
| seed1001:assembly_0000 | block_04_1:-x | block_04_1:-x | block_04_1:-x | block_04_1:-x | block_04_1:-x | 0.0000 |
| seed1002:assembly_0000 | block_04_1:-x | block_04_1:-x | block_04_1:-x | block_04_1:-x | block_04_1:-x | 0.0000 |

Pilot only: no information benefit established; no adaptive probe selection added.

Decision utility (fixed before collection): 100 * removal_success - 100 * collapse - 50 * unsafe_or_infeasible_failure - 1000 * peak_neighbor_displacement_m - 0.1 * peak_contact_force_N; runtime excluded; utilities within 0.05 are tied by default.

Each candidate is a full physical rollout from the same saved assembly. The nominal model uses fixed coefficients for the three explicit contact-pair families; the ensemble averages outcomes under hypotheses for those same families. Their true values are used only by the labelled evaluation oracle. Ranking records retain tied preferred sets, strict pair reversals, and oracle regret; deterministic tie breaking alone is not evidence of consequential uncertainty.

The physical probe is prescribed in the config, executed once on the live world, and never undone there. After capturing its features, one shared physical withdrawal clears the tool before changing targets. Update and ignore branches fork the identical post-probe-and-withdrawal integration and controller state. Candidate feasibility is checked once on that common physical state, with every rejection recorded; both branches compare the same feasible subset. Both retain loosening, displacement and any changed velocities. The same post-probe hypothesis rollouts serve both branches; only the Gaussian force/displacement likelihood weights differ. Distinct probe-end and branch-start hashes verify the branch states. Selected true-physics outcomes are evaluations of those choices, not inputs to inference.

Scope: small synthetic simulation pilot with known geometry/masses and ideal full-state observation shared by every model. Uncertainty covers the explicit block–block, block–table/floor, and block–tool pair coefficients. Ordinary geometry fallback friction and other as-built properties are held fixed and treated as known. The finite ensemble may miss the continuous sampled truth; noise floors are stated assumptions, not calibrated sensor statistics. The benchmark is not evidence of real-block calibration or an implementable robot state estimator.

True-physics initial removals: 0/12; post-probe true-physics removals: 0/12. Regret compares the fixed utility even when every removal fails; changing the least damaging failed action is not successful removal.

Collection used three parallel one-assembly shards with explicit seeds 1000, 1001, and 1002. Each shard was limited to one initialization attempt, so accepted geometries cannot overlap through resampling. The manifest contains the exact per-shard configs and reproduction command. `decisions.json`, `rollouts.csv`, and `assemblies.json` are compact tracked evidence; the cached nominal forecast view in the CSV is not an additional independent rollout.

All three probes changed belief weights, with posterior total-variation distances from the uniform prior of 0.598, 0.400, 0.599. None changed the selected action. All branch pairs retained identical full integration/controller snapshots after physical withdrawal.

Independent repeatability check: all 12 initial true-physics oracle trials match the separate candidate benchmark in initial snapshot hash, termination, force, motion, and simulated duration (numeric tolerance 1e-12; wall time excluded). See [oracle-reproducibility.json](oracle-reproducibility.json).

Contact-scope audit: 21 collision-bearing removal executions produced 42 latched pair events; every reported pair was an explicit block–tool contact. No ordinary-contact fallback or unclassified forecast-probe collision was reported. This audits the runtime collision threshold, not every sub-threshold contact. See [contact-scope-audit.json](contact-scope-audit.json).
