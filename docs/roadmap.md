# Roadmap: perceive, reconstruct, calibrate, imagine, extract

Goal: extract as many of the 54 blocks as possible before the tower collapses. Each extraction is preceded
by a fresh multi-view survey and a reconstruction of the tower in MuJoCo; a calibrated digital twin predicts
the outcome of candidate pushes, the robot commits to a safe one and probes when the prediction is uncertain.

## 1. Where the project stands

| Stage | State | Where |
| --- | --- | --- |
| FR3 control over FCI, force probe, wrench monitor | working on the real robot | `franka/` |
| D405 on the Franka Hand, board, hand-eye (16 poses: 5.4 mm rms board spread, 0.5 deg) | done, usable, not yet good | `camera/`, `camera/calibration/handeye.json` |
| Tower position fixed with tape, 108 stickers (20 mm, `DICT_5X5_250`) on the end faces | done | `Markers/` |
| Viewpoint planning (IK + collision + own RRT-Connect), real camera mount: 108/108 markers, 16 views | simulation only, no Hand geometry, ideal rendering | `fr-jenga survey --config configs/survey-real.json` |
| Marker -> robot-frame check against the nominal tower | script ready, not run on the real tower | `camera/03_check_markers.py` |
| Tower reconstruction from detections (no assumed block order; hand-eye self-calibration; moved-block detection; MuJoCo twin that stands still) | done on one real scan (24 views): split-half repeatability median 0.9 mm; simulated shuffled-tower tests 0.3 mm / 0.2 deg | `src/fr_jenga/reconstruct*.py`, `scripts/reconstruct_tower.py`, `franka/14_capture_scan.py` |
| Push model calibration (digital twin) | **missing**; current model is pessimistic (3 of 51 pushes succeed, friction 0.2 vs 0.4 changes nothing) | `docs/push-study.md` |
| Imagination / safe-action selection | partial: `information.py` (probe value), `stability.py`, `feasibility.py` | |
| Closed loop and experiments | **missing** | |

## 2. Next actions, in order

1. **Run `python camera/03_check_markers.py --ip 172.16.0.2 --freedrive` over the real tower** (hand-guide to
   about 25-35 cm from each face, SPACE to log). It answers three questions with data: do the 20 mm stickers
   decode at working distance and under your lighting (glare seen on the table), how far is the real tower from the
   taped nominal pose (dx, dy, dyaw), and what is the marker position scatter. Also check the A/B end convention:
   `markers.py` assumes A = the block's local -x end.
2. **Measure the physical objects** (the model is only as good as these): mass of all 54 blocks (0.01 g scale),
   length, width, height of at least 10 (calipers; the push study assumed 152 x 50 x 30 mm, 0.12 kg), static
   friction by the tilting-plane test for wood-on-wood, wood-on-table and wood-on-fixture (10 repeats each).
   Write them to `configs/measurements.template.json` format.
3. **Improve hand-eye** if step 1 shows more than ~3 mm scatter: re-collect samples at 25-35 cm only (errors
   were 3 mm there and up to 9 mm at 50 cm), keep the board flat and the lighting even.
4. **Model the real end effector in the planner**: Franka Hand collision boxes (the camera sits 58 mm behind
   the fingertip centre), the camera cable, and the real table. Then switch the planner to OMPL
   (`pip install ompl` has a Python 3.11 wheel, version 2.0.1) with RRTConnect and MuJoCo contact queries as the
   state validity checker; keep the current planner as a regression reference.
5. **Reconstruction module** (section 3). 6. **Calibration experiments** (section 4).
7. **Imagination and decision rule** (section 5). 8. **Closed loop and the paper experiments** (section 6).

## 3. Reconstruction (detections -> MuJoCo tower)

* **Measurement**: every decoded marker gives four image corners. Use the corners, not the pose, as
  observations: residual = projected corner minus detected corner (1 px noise to start, then estimate it
  from the real data). A single 20 mm marker has a depth error of about 1 % (2.7 mm at 25 cm in the synthetic
  test) and a planar-pose ambiguity at oblique angles, so fuse many views.
* **State**: per present block a pose (x, y, yaw free; roll and pitch with a tight prior around 0, sigma about
  1 deg, because blocks lie flat; z from the support structure). Known: block size, the marker's place on
  its end face, ID -> block/end, which blocks have been removed (you remove them; the state shrinks).
* **Estimation**: nonlinear least squares over all views (robot pose from FK, hand-eye as a nuisance
  parameter with its covariance, 5 mm / 0.5 deg to start), with constraints as soft terms or a final QP:
  no interpenetration, support from below, within the tower footprint. Report a covariance per block.
* **Consistency check**: load the result into MuJoCo, let it settle with gravity, and require that
  nothing moves more than a tolerance (this also rejects physically impossible reconstructions). The
  settle displacement is itself a diagnostic.
* **Between extractions**: warm start from the previous state; the survey re-plans only the views whose
  markers changed or were occluded.
* **Validate** on the real tower against caliper / ruler measurements of a few blocks (error in mm and degrees),
  and by leaving each marker out in turn.

## 4. Digital-twin calibration (system identification)

* **Parameters**: block-block, block-table and tool-block friction, contact stiffness/damping (solref, solimp)
  and solver settings (`impratio`, `condim`), block mass and dimensions (measured, not fitted), arm
  compliance of the push controller. The push study found friction-insensitive failures, so the contact
  model, not the friction value, is the first suspect: fix that with data.
* **Data**: `franka/08_push_probe.py` gives force along the push and displacement; log per experiment the
  block, the layer, the load above, the velocity and the force limit. Cover: free block on the table, a block
  in the bottom layer under load, middle and top layers, several speeds.
* **Method**: simulate the same experiment, compare force-displacement curves (stick force, slip onset, force
  during slide, resulting displacement of the neighbours), fit with a derivative-free optimizer (CMA-ES) or
  approximate Bayesian computation to obtain a **posterior, not a point estimate**; the posterior feeds the
  imagination. Hold out whole blocks/layers for validation and report error with confidence intervals.
* **Sim-to-real gap you must report**: the compliant arm and the controller of the real push, tracked by the
  twin as a model of the same impedance.

## 5. Imagination and decision

* For each candidate block and side: sample N parameter sets from the posterior and tower states from the
  reconstruction covariance, simulate the planned push, record (collapse, displacement of other blocks, peak
  force, success). Estimate P(collapse) with a Clopper-Pearson upper bound.
* Rule: among candidates with P(collapse) upper bound below a risk level epsilon, take the one that preserves
  the most future removable blocks (expected number of remaining feasible pushes, one-step lookahead first).
* If no candidate is safe but some are uncertain: choose a probe (small displacement at low force or a
  compliant push) with the largest expected information gain about the parameters that decide the outcome
  (`information.py` is the start), update the posterior, repeat. Stop when nothing meets epsilon.
* Report epsilon, N and the stopping rule in the paper; they are experimental parameters, not tuning.

## 6. Experiments for the paper

* **Primary metric**: blocks extracted before collapse (or before the policy stops), over at least 10 tower
  rebuilds per method; report mean, median and a bootstrap confidence interval, and collapse rate.
* **Baselines**: random order; a heuristic (top layers first, middle blocks first); the policy with an
  uncalibrated model; the policy with a calibrated model without probing; the full policy. Ablations on
  multi-view reconstruction and on the posterior.
* **Prediction quality**: calibration of the twin's collapse and displacement predictions against the real
  outcomes (reliability diagram, Brier score), on pushes not used for fitting.
* **Controls**: same tower build procedure, tape mark, lighting, block order of the physical set, logging of every
  run (images, joint states, forces, decisions) with a fixed random seed.

## 7. Known limits to state or remove

Hand-eye accuracy of about 5 mm today; 20 mm markers at 25-35 cm; the free-drive and camera cable dropouts
seen on the D405 (route the cable); the current push controller cannot fully extract the lower layers in the
simulation; layer 0 is not reachable with the current drop fixture (study result), so plan on at most 51 of 54
blocks unless the tool changes; the scene model has no Franka Hand yet.

## 8. Push-model calibration: decisions and plan (2026-10-18)

Decisions: the pusher is the hand's **closed fingertips** (patch about 56 mm wide x 21 mm tall; the end face of a block is
50 x 30 mm, so expect the patch to touch neighbouring blocks' edges; the twin's pusher must use the same geometry);
**small pushes only, 15-25 mm**, on middle-upper layers, push back and re-scan after each; block masses are to be weighed
later (until then friction is identified only as the product friction x mass).

Nominal twin prediction to compare against (friction 0.4, 0.12 kg, 5 mm/s, `block_14_1`, 30 mm): peak force 3.9 N, block
moves 22.9 mm, the blocks above are dragged by 20.8 mm. The force estimate resolves about 0.5 N, so layers >= 12 give
measurable force; the top layers (a push force of about 0.5 N) do not.

Next steps: (1) a pusher model in the twin with the fingertip patch and the hand/camera, compliance matching the
Cartesian-impedance push of `franka/08_push_probe.py`; (2) push-pose feasibility for the hand on the reconstructed tower
(faces looking at the robot only; stroke limited to about 40 mm before the hand body meets the face); (3) a push runner that
logs force estimate, commanded-minus-measured lead and joint states per millimetre; (4) fit friction, contact
stiffness and (once weighed) mass to the force-displacement curves with a posterior, validate on held-out blocks.
