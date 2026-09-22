# Persistent-world numerical validation

Result: **PASS** (37/37 checks).

Numerical simulator evidence; nominal friction is not calibrated against real blocks.

## Effective contact parameters

All readbacks use actual `data.contact` and verify friction, dimension, solref and solimp.

| Pair | Configured sliding/torsional/rolling | Observed five friction coefficients |
| --- | --- | --- |
| block_block | `(0.41, 0.002, 7e-05)` | `[0.41, 0.41, 0.002, 7e-05, 7e-05]` |
| block_table | `(0.09, 0.003, 8e-05)` | `[0.09, 0.09, 0.003, 8e-05, 8e-05]` |
| block_tool | `(0.13, 0.004, 9e-05)` | `[0.13, 0.13, 0.004, 9e-05, 9e-05]` |

| Physical fixture | Displacement at μ=0.05 (mm) | At μ=0.7 (mm) |
| --- | ---: | ---: |
| block_block | 10.778704 | 0.007988 |
| block_table | 10.777765 | 0.007897 |
| block_tool | 4.212084 | 0.020151 |

Tool sensitivity uses a stationary tool and a block constrained against rotation to isolate sliding friction. Coefficients are nominal.

## Initial stability gate

| Assembly | Status | Settling time (s) | Accepted stable window (s) | Warnings |
| --- | --- | ---: | ---: | ---: |
| single | ready | 0.250 | 0.250 | 0 |
| stack | ready | 0.271 | 0.250 | 0 |
| tower | ready | 0.296 | 0.250 | 0 |
| variable_stack | initialization_rejected | 5.000 | 0.000 | 0 |

The variable stack has seeded 10–20 μm dimension/assembly variation. Rejection records continued settling without executing a probe.

## Snapshot and live continuation

Counterfactual force/motion trace maximum difference: `0.0`.
Integration-state maximum difference: `0.0`.
Withdrawal preserves `0.915843` mm of probe displacement.

## Fixed FR3 and changed targets

| Selected target | Side | Fixed base position (m) | Fixed base quaternion |
| --- | --- | --- | --- |
| block_00_1 | -x | `[-0.7605, 0.0, 0.4]` | `[1.0, 0.0, 0.0, 0.0]` |
| block_00_1 | +x | `[-0.7605, 0.0, 0.4]` | `[1.0, 0.0, 0.0, 0.0]` |
| block_00_0 | -x | `[-0.7605, 0.0, 0.4]` | `[1.0, 0.0, 0.0, 0.0]` |
| block_01_2 | +y | `[-0.7605, 0.0, 0.4]` | `[1.0, 0.0, 0.0, 0.0]` |

| Candidate | Side | Feasible | Reason |
| --- | --- | --- | --- |
| block_00_0 | -x | True | complete: feasible |
| block_00_1 | -x | True | complete: feasible |
| block_00_1 | +x | False | approach: unreachable |

Live sequence: probe_complete → withdrawal_complete → probe_complete.
The first target retains `1.317514` mm displacement after probing a second target, with no reset/restore in this episode.

Sampled collision/IK filter uses current block poses; it does not predict post-contact block motion or certify continuous collision freedom.

`report.json` includes every check, exact settings, package versions, and source hashes. Action subdirectories include physical traces and source snapshots; `snapshot_comparison.npz` contains comparison vectors, not a portable WorldState.
