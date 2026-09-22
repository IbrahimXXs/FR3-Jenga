# Candidate and information comparison protocol

The pilot evaluates full removal, including withdrawal and settling, with one
fixed FR3 base. The six-layer stack provides a manageable first experiment with
18 independent blocks. The 54-block scene remains available; results from this
pilot must not be described as a full-tower benchmark.

## Candidate dataset

Run from the `fr-jenga` environment:

```bash
python scripts/benchmark_candidates.py --config configs/benchmark-pilot.json --workers 6 --output results/candidate-run
```

The configuration requests 20 accepted assemblies and six candidates from each.
The prescribed library contains the center and outer slot on layers 0, 2 and 4,
all approached from `-x`. These have five, three and one layers above them.
Each candidate must pass the approach, push and withdrawal trajectory filter;
selection never uses a removal outcome. The requested stroke is 85 mm at
10 mm/s with a 2 N command limit. Geometric feasibility is not a prediction of
successful removal, and physical aborts remain in the dataset.

Initialization uses the sustained stability gate. The report separates unstable
initializations, assemblies with insufficient feasible candidates, feasibility
rejections and execution failures. The initialization rejection denominator is
**every attempted assembly**, including those later rejected for reachability.
The attempt limit prevents silently searching forever for a favorable population.

Variation is explicitly synthetic: dimension standard deviations are
1/1/0.5 µm, mass standard deviation is 1 g, spacing standard deviation is 2 µm,
horizontal assembly-position standard deviation is 1 µm and yaw standard deviation
is 10 µrad. The very small geometry perturbations exercise seeded variation;
they are not estimates of wooden-block manufacturing tolerances. Sliding friction
is sampled independently over [0.2, 0.65] for block–block and block–table contacts,
and [0.15, 0.45] for block–tool contacts. Torsional and rolling coefficients are
held at the configured defaults. Changing the seed alone on default nominal
geometry is rejected as a varied benchmark protocol.

Every candidate restores exactly the same full integration/controller/episode
snapshot for its assembly. Process workers regenerate the same model, verify its
XML hash, then verify the transferred snapshot digest before stepping. This is an
explicit alternative-action comparison, not the behavior of a live robot episode.

`assemblies.jsonl` records the sampled block properties, true coefficients,
stability reports and all candidate feasibility decisions. `trials.jsonl` records
removal success, geometric clearance, collapse, force and disturbance peaks,
simulation and wall-clock runtime, withdrawal completion and rejection details.
Assembly load descriptors report the mass above a layer, not an inferred contact
load on one particular block. Episode references survive transit and action
boundaries; a transient failure cannot be removed by taking a new baseline.

Output is incremental. An interrupted candidate run can be continued with
`--resume` only when both configuration and source hashes match. A fresh output
directory is required for a changed implementation.

## Uncertainty and matched physical probes

```bash
python scripts/compare_information.py --config configs/information-pilot.json --output results/information-run
```

This smaller comparison uses three accepted assemblies and four candidates. Each
candidate is simulated under nominal coefficients, five declared friction
hypotheses, and separately under the true simulated coefficients for evaluation.
The nominal and ensemble rankings are finalized before the oracle is evaluated.
The hypothesis distribution is discrete and need not contain the continuous truth.

Every model uses the same known geometry, mass and ideal simulator state.
The uncertain quantities are the three explicit block–block, block–table and
block–tool contact-pair coefficient families. Other model properties, including
fallback geometry friction for unintended contacts such as tool–table contact,
remain at the as-built values across hypotheses and are treated as known. This
scope does not test uncertainty in every possible contact or in perception/state
estimation. The information evidence audits reported collision contact classes.
Expected utility is fixed before collection:

```text
100 × removal_success − 100 × collapse − 50 × unsafe_or_infeasible_failure
− 1000 × peak_neighbor_displacement_m − 0.1 × peak_contact_force_N
```

Runtime is reported but does not affect utility. Scores within 0.05 are treated as
tied. Reports preserve preferred sets, strict pairwise ranking reversals, selected
actions and oracle regret. A different tie-breaking choice alone is not evidence
that uncertainty changes the preferred action.

The prescribed probe pushes the interior block `block_02_1` by a commanded 1 mm.
Hypothesis forecasts occur in isolated copies. The live world executes that probe
once, physically withdraws and settles, then both branches copy that complete
**post-probe-and-withdrawal** state. Probe observations are recorded before
withdrawal. Both branches use the same feasible post-withdrawal candidate set;
infeasible choices are recorded and cannot receive a favorable zero-motion score.
One branch updates
the hypothesis weights with a Gaussian likelihood on mean resisting force, peak
force and target displacement; the other retains the prior. Their noise/model
mismatch floors are 0.10 N, 0.15 N and 0.2 mm. These are stated assumptions, not
calibrated noise estimates. Hash equality verifies that both branches start with
identical physical displacement, velocities and controller history.

The same candidate forecasts can be reused across these identical branches:
only the weights differ. Selected actions are evaluated under true simulated
physics after ranking, and those outcomes never update the model. The live world
retains the probe and withdrawal effects; it is never restored to its pre-probe state.
A failed physical probe or withdrawal ends the comparison and remains an episode failure.

Adaptive probe selection is intentionally deferred until this fixed-probe
comparison establishes a useful information effect. The small pilot reports
negative or inconclusive results without retuning its population or utility.

## Review evidence

Compact [validation](evidence/validation/summary.md),
[candidate](evidence/benchmark/report.md) and
[information](evidence/information/report.md) reports live in `docs/evidence/`,
outside the ignored raw-results directory. Manifests identify the Git base commit,
dirty status, exact source hashes, configurations and software versions. A dirty
working tree is explicitly identified rather than attributed to a clean commit.
Full raw trajectories can be regenerated locally; neither numerical repeatability
nor this synthetic pilot establishes physical calibration.
