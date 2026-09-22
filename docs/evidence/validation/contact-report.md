# Nominal numerical validation

Overall regression result: **PASS**.

Nominal numerical regression only; no real-block calibration or experimental validation.

Challenge runs record observed outcomes without prescribing success. All actions must pass initialization, remain finite without warnings, and support any success claim with final clearance and settling.

| Experiment | Expected outcome | Actual outcome | Target displacement (m) | Peak contact force (N) | Settled |
| --- | --- | --- | ---: | ---: | --- |
| single_probe | probe_complete | probe_complete | 0.0009158 | 0.124368 | True |
| single_probe_repeat | probe_complete | probe_complete | 0.0009158 | 0.124368 | True |
| single_partial_dt_0.001 | travel_limit | travel_limit | 0.0199273 | 0.124368 | True |
| single_partial_dt_0.0005 | travel_limit | travel_limit | 0.0199131 | 0.108192 | True |
| single_partial_tighter_solver | travel_limit | travel_limit | 0.0199273 | 0.124368 | True |
| single_removal | successful_removal | successful_removal | 0.0770242 | 0.124368 | True |
| single_force_abort | force_limited_abort | force_limited_abort | 0.0000075 | 0.078054 | True |
| single_timeout | timeout | timeout | 0.0000000 | 0.000000 | True |
| stack_probe | probe_complete | probe_complete | 0.0005522 | 0.315963 | True |
| stack_removal | observational challenge | travel_limit | 0.0724611 | 0.210644 | True |
| tower_probe | probe_complete | probe_complete | 0.0004331 | 0.326104 | True |
| tower_removal | observational challenge | collapse | 0.0999287 | 0.375794 | True |
| tower_top_removal | successful_removal | successful_removal | 0.1088020 | 0.225595 | True |
| fr3_single_removal | successful_removal | successful_removal | 0.0774091 | 0.181464 | True |
| fr3_tower_probe | probe_complete | probe_complete | 0.0003443 | 2.153687 | True |

`stack_removal`: Observed challenge: final settling can undo transient clearance; report the actual stopping reason and require evidence for any success claim.

`tower_removal`: Observed challenge: pushing under the top layer can disturb neighbors; report the actual physical outcome rather than expecting removal.


Repeated-probe maximum trace difference: `0.0` (fields retain their SI units).

## Single-block partial-push time-step comparison

| Metric | 1 ms | 0.5 ms | Absolute difference |
| --- | ---: | ---: | ---: |
| target_displacement_m | 0.019927348 | 0.019913062 | 1.428588e-05 |
| peak_contact_force_N | 0.12436802 | 0.10819212 | 0.016175899 |
| sampled_resisting_impulse_Ns | 0.14823425 | 0.14853395 | 0.0002996962 |

Motor effort is capped; contact impacts can exceed that cap. Contact-force peaks are measured every physics step. Impulse is approximated from 10 ms trace samples.

Displacement difference <0.5 mm is a regression check. Peak-force and impulse differences are reported without claiming force convergence or agreement with real wood.

## Single-block partial-push solver comparison

| Metric | 100 iterations, tolerance 1e-10 | 200 iterations, tolerance 1e-12 | Absolute difference |
| --- | ---: | ---: | ---: |
| target_displacement_m | 0.019927348 | 0.019927348 | 9.8746011e-13 |
| peak_contact_force_N | 0.12436802 | 0.12436802 | 2.220446e-16 |
| sampled_resisting_impulse_Ns | 0.14823425 | 0.14823425 | 4.6351811e-15 |

## Unforced tower

| Time step (s) | Maximum displacement (m) | Maximum lateral displacement (m) | Warnings |
| ---: | ---: | ---: | --- |
| 0.001 | 0.00039868073 | 8.3815337e-08 | 0 |
| 0.0005 | 0.00039868071 | 8.3746794e-08 | 0 |

Each action directory contains `summary.json`, `metadata.json`, `trace.csv`, `states.npz`, `scene.xml`, and `trace.png`. See `report.json` for individual checks and exact settings in each experiment's summary.
