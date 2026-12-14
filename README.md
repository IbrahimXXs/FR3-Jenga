<div align="center">

# Towards Autonomous Jenga Manipulation

**Probe-then-extract with a calibrated digital twin and a predictive safety filter on a Franka FR3**

ROB8501 Motion Planning and Control in the Age of AI · Final Project · Group 4 · MBZUAI<br>
Ibrahim Alsarraj (lead) · Yuhao Wang · Ali Alghfeli

[**Report (PDF)**](submission/G4_Final_Report.pdf) ·
[**Demo video**](submission/G4_Demo_Video.mp4) ·
[**Reproducibility**](docs/REPRODUCIBILITY.md) ·
[**Experiment logs**](docs/EXPERIMENT_LOGS.md) ·
[**Contributions**](submission/G4_Individual_Contributions.pdf)

<img src="docs/media/real_loop.gif" height="212" alt="One extraction on the real robot">&nbsp;<img src="docs/media/twin_go_nogo.gif" height="212" alt="Two imagined extractions in the digital twin">

<sub><b>Left:</b> one extraction on the real robot (hardware, sped up 10 to 18 times): push 40 %, grasp, pull, carry, place, align.
<b>Right:</b> two extractions imagined in the digital twin (simulation) from the same real scan: a loose block that was taken, and the load-bearing block next to it that was never pushed.</sub>

</div>

---

## Contents

| Part | Jump to |
| --- | --- |
| **The project** | [Overview](#overview) · [Results at a glance](#results-at-a-glance) · [How it works](#how-it-works) |
| **How it works** | [Problem](#1-the-problem) · [Digital twin](#2-digital-twin-calibrated-on-real-pushes) · [Probe and safety filter](#3-probe-belief-update-and-safety-filter) · [Planning and control](#4-motion-planning-and-control) · [Fallback](#5-fallback-and-recovery) · [Cell layout](#6-cell-layout-optimised-in-simulation) · [Speed-up](#7-how-we-made-it-faster) |
| **Using the code** | [Repository layout](#repository-layout) · [Requirements](#requirements) · [Install](#install) · [Run without a robot](#run-without-a-robot) · [Run on the robot](#run-on-the-robot) |
| **Submission** | [Submission index](#submission-index) · [Reproducing the reported results](#reproducing-the-reported-results) · [Third-party code](#third-party-code-and-assets) · [Version](#submitted-code-version) · [People and the robot](#people-and-the-robot) |
| **Reference** | [Simulator reference](#simulator-reference) |

## Overview

A Franka FR3 with its standard two-finger hand and a wrist RGB-D camera takes blocks out of a full 54-block
tower and stacks them on top, one block per round, until no block is safe to take.

1. **Scan and reconstruct.** The wrist camera reads the ArUco stickers on both ends of every block from a
   planned viewpoint tour; all block poses are estimated jointly and loaded into a MuJoCo digital twin.
2. **Choose.** A reach check plans the whole action for each candidate (push line, grasp, carry to the top).
   The twin, calibrated on real pushes, imagines each reachable candidate under a particle belief over its
   parameters and scores the risk.
3. **Probe.** The robot picks up a push tool and pushes the chosen block 10 mm at 4 mm/s under a force limit.
   The measured force reweights the belief.
4. **Decide.** A go rule on the updated forecast accepts or refuses the block (collapse, tipping, placement,
   grip, tower movement, and how well the twin explains the probe).
5. **Extract in two steps.** GO: the rod pushes the block 40 % out, the tool goes back to its socket, the hand
   grasps the end that sticks out, pulls the block straight out, carries it clear of the tower, sets it down
   on top, aligns it and confirms it with the depth image. NO-GO: the rod backs out and the block is left alone.
6. **Rescan and repeat.**

The robot has no external force sensor: forces come from the arm's joint-torque estimate.

<p align="center"><img src="docs/media/fig_overview.png" width="100%" alt="One round of the closed loop: real-robot stages and digital-twin stages"></p>
<p align="center"><img src="docs/media/real_sequence.jpg" width="100%" alt="Probe, pushed 40 %, grasp, carry, set down"></p>
<p align="center"><sub>One round of the closed loop. The probe (stage 4) is small and reversible; the commitment (stage 6) happens only after the go rule holds on the updated belief. Photos: the same round on hardware (probe, pushed 40 %, grasp, carry, set down).</sub></p>

## Results at a glance

| Quantity | Value |
| --- | --- |
| Probes, and the safety filter's decisions | 40 probes: 29 GO, 11 NO-GO |
| Blocks taken out and restacked on top | 29 (21 on build A with the normal run, tower 18 to 25 layers; 8 on build B with the layer-first run) |
| Tower collapses | 0; all 54 blocks are present in every final scan |
| Twin force error on held-out pushes (69 calibration pushes) | 3.80 N with the start values, 0.83 N after the fit |
| Full cycle per block, scan to confirmed stack | 26.6 min (normal run, median of 5) to 15.4 min (layer-first run, median of 5) |
| Choosing a block | 576 s (normal run, median) to 138 s (layer-first run, median) |

Every number in this table is recomputed from the logs in this repository by
`python scripts/summarize_sessions.py` (no robot needed).

<p align="center"><img src="docs/media/fig_calibration.png" width="100%" alt="Calibration of the twin on real pushes"></p>
<p align="center"><sub><b>Twin calibration on 69 real pushes.</b> (a) Inside one layer the push force differs by more than a factor of ten: one or two blocks carry the load. (b) Twin against real force before and after the fit; r is their correlation coefficient. (c) Force error on the n held-out pushes: only a thickness parameter per physical block makes the twin predictive (3.80 N to 0.83 N).</sub></p>

<table>
<tr>
<td width="50%"><img src="docs/media/fig_filter.png" alt="All 40 decisions after the probe"></td>
<td width="50%"><img src="docs/media/fig_sim_policies.png" alt="Selection policies compared in the twin"></td>
</tr>
<tr>
<td><sub><b>All 40 decisions after the probe</b> (real robot; filled: build A, open: build B). Blocks that got a GO are loose and forecast little tower movement.</sub></td>
<td><sub><b>Selection policies compared in the twin</b> (simulation, first extraction from a real scan). A random or top-down choice is unsafe in a quarter to a third of the cases; the calibrated twin with the probe in none. n is the number of hidden parameter sets tried as the truth.</sub></td>
</tr>
</table>

## How it works

### 1. The problem

After $`k`$ extractions the tower state is $`x_k=\{T_j\}_{j\in\mathcal{B}_k}`$, the pose $`T_j\in SE(3)`$ of every
block $`j`$ in the set $`\mathcal{B}_k`$ of blocks in the tower. It evolves under contact dynamics
$`x_{k+1}=f_\theta(x_k,a_k)`$, where $`a_k`$ is the action of round $`k`$ and $`\theta`$ collects the physical
parameters. A scan gives an estimate $`\hat x_k`$ of the state, but no camera can see $`\theta`$, so the robot
keeps a belief $`b_k(\theta)`$ over it. An action $`a=(j,e,d)`$ names a block $`j`$, an end face $`e`$ and a push
depth $`d`$, and is executed by a joint trajectory $`q_a(t)`$ over time $`t`$. The robot should restack as many
blocks as possible while every extraction stays safe with high probability:

```math
\begin{aligned}
\max_{a_0,a_1,\dots}\quad & \sum_{k}\mathbf{1}[\text{block } j_k \text{ restacked}]\\
\text{s.t.}\quad & P_m(b_k,a_k)\le\epsilon_m\quad \forall m\in\mathcal{M}\\
& \bar D(b_k,a_k)\le D_{\max}\\
& q_{a_k}(t)\in\mathcal{C}_{\mathrm{free}}(\hat x_k)\\
& |\dot q_{a_k}(t)|\le\alpha\,\dot q_{\max},\quad |\ddot q_{a_k}(t)|\le\alpha\,\ddot q_{\max}
\end{aligned}
```

The probability of an unsafe outcome $`m`$ and the expected tower movement are estimated by rolling out the
digital twin $`\hat f`$ for the $`N`$ particles $`\theta_i`$ of the belief, with weights $`w_i`$:

```math
P_m(b,a)=\Pr_{\theta\sim b}\big[f_\theta(\hat x,a)\in\mathcal{U}_m\big]\ \approx\ \sum_{i=1}^{N}w_i\,\mathbf{1}\big[\hat f_{\theta_i}(\hat x,a)\in\mathcal{U}_m\big],
\qquad \bar D(b,a)=\sum_{i=1}^{N}w_i\,D_i
```

We solve the problem greedily, one extraction at a time. Among the actions with a feasible trajectory the
robot takes the one with the lowest predicted risk:

```math
a_k^\star=\arg\min_{a\in\mathcal{A}(\hat x_k)}\ \sum_{m\in\mathcal{M}}c_m\,P_m(b_k,a)+\bar D(b_k,a)
```

Before $`a_k^\star`$ is committed, a probe updates $`b_k`$ to $`b_k^{+}`$ and the constraints are checked again on
$`b_k^{+}`$ ([step 3](#3-probe-belief-update-and-safety-filter)). The full formulation is in Section III of the
[report](submission/G4_Final_Report.pdf).

| Symbol | Meaning |
| --- | --- |
| $`k`$ | Round: the number of extractions so far |
| $`x_k`$, $`\hat x_k`$ | Tower state (the pose $`T_j`$ of every block $`j`$ in the tower, $`j\in\mathcal{B}_k`$) and its estimate from the scan |
| $`\theta`$ | Parameters the camera cannot see: block-block friction $`\mu_b`$, tool-block friction $`\mu_t`$, contact time constant $`\tau_c`$, friction-cone impedance ratio $`\kappa`$, and one thickness deficit $`u_j`$ per block |
| $`f_\theta`$, $`\hat f_\theta`$ | The real contact dynamics and the digital twin |
| $`b_k`$, $`b_k^{+}`$ | Belief over $`\theta`$ before and after the probe: $`N=16`$ particles $`\theta_i`$ with weights $`w_i`$ |
| $`a=(j,e,d)`$ | Action: block $`j`$, end face $`e`$, push depth $`d`$. $`a_k=(j_k,e_k,d_k)`$ is the action of round $`k`$ and $`a_k^\star`$ the one chosen |
| $`q_a(t)`$ | Joint trajectory that executes $`a`$, over time $`t`$ |
| $`\mathbf{1}[\cdot]`$ | Indicator function: 1 when the statement holds, 0 otherwise |
| $`\mathcal{M}`$, $`\mathcal{U}_m`$, $`\epsilon_m`$ | The unsafe outcomes $`m`$ (collapse, pushed block tips, slip in the grasp, block not placed), the set of rollout results that count as outcome $`m`$, and its probability limit |
| $`P_m(b,a)`$ | Probability of outcome $`m`$ for action $`a`$ under belief $`b`$ |
| $`D_i`$, $`\bar D`$, $`D_{\max}`$ | Tower movement in rollout $`i`$ (the largest shift in mm plus twice the tilt in degrees plus the drop in mm of any other block), its expectation over the belief, and its limit |
| $`\mathcal{C}_{\mathrm{free}}(\hat x_k)`$ | Collision-free joint space around the scanned tower |
| $`\dot q_{\max}`$, $`\ddot q_{\max}`$, $`\alpha`$ | FR3 joint speed and acceleration limits, and the scale $`\alpha=0.15`$ applied to them |
| $`\mathcal{A}(\hat x_k)`$ | The actions with a feasible trajectory (push line, grasp and carry all plan) |
| $`c_m`$ | Fixed weights: 100 for a collapse, 60 for a tip, 40 for a block not placed, 30 for a slip. A predicted push force above 14 N adds 30 times its probability |

### 2. Digital twin calibrated on real pushes

Every scan is rebuilt in MuJoCo with one rigid body per block. The twin has four global parameters and one
**thickness deficit per physical block**, which decides which block of a layer carries the load. It is fitted
with CMA-ES on 69 real pushes that are replayed kinematically from the logged joint angles; the tower is
always rebuilt in the same block order, so a deficit belongs to a block and carries over between builds.
The calibration figure above shows the result; details are in [docs/calibration.md](docs/calibration.md).

### 3. Probe, belief update and safety filter

<p align="center"><img src="docs/media/twin_go_nogo.jpg" width="62%" alt="Two imagined rollouts from the same real scan"></p>
<p align="center"><sub>Simulation: two rollouts imagined from the same real scan. Left: the loose block that was chosen. Right: the load-bearing block of the same layer, P(collapse) = 1.00, never pushed.</sub></p>

The belief is a set of $`N=16`$ particles $`\theta_i`$ with weights $`w_i`$ over the twin's parameters. Before
every extraction the robot pushes the chosen block 10 mm at 4 mm/s with the tool. The probe is replayed in
every particle, and the mismatch between prediction and measurement reweights the belief:

```math
v_i=\left(\frac{F_i-F_{\mathrm{obs}}}{0.5+0.1\,|F_{\mathrm{obs}}|}\right)^{2}+\frac{1}{|\mathcal{N}|}\sum_{n\in\mathcal{N}}\left(\frac{\delta_{i,n}-\delta_{\mathrm{obs},n}}{0.8\ \mathrm{mm}}\right)^{2},
\qquad w_i^{+}\propto w_i\,\exp(-v_i/4)
```

Here $`v_i`$ is the residual of particle $`i`$; $`F_i`$ and $`F_{\mathrm{obs}}`$ are the contact force along the push
(in N) predicted by particle $`i`$ and measured; $`\mathcal{N}`$ is the set of neighbouring blocks;
$`\delta_{i,n}`$ and $`\delta_{\mathrm{obs},n}`$ are the predicted and measured displacement of neighbour $`n`$; and
$`w_i^{+}`$ is the updated weight. The particles are resampled when the effective sample size
$`1/\sum_i w_i^2`$ falls below $`N/2`$, and the belief is kept from round to round.

The go rule then acts as a predictive safety filter: the push is committed only if the updated belief
$`b^{+}`$ and the action $`a`$ lie in the safe set

```math
\mathcal{S}=\{(b,a):\ D_{\max}-\bar D(b,a)\ge 0,\ \ \epsilon_m-P_m(b,a)\ge 0\ \ \text{for all } m\in\mathcal{M}\}
```

and at least one particle explains the probe:

| Checked on the belief after the probe | Symbol | Limit |
| --- | --- | --- |
| P(collapse): other blocks tilt, drop or shift | $`P_m`$ | $`\epsilon_m=0.20`$ |
| P(tip): the pushed block tips over the edge below | $`P_m`$ | $`\epsilon_m=0.20`$ |
| P(slip): the pull force exceeds the grip | $`P_m`$ | $`\epsilon_m=0.35`$ |
| P(not placed): the stacked block misses its slot | $`P_m`$ | $`\epsilon_m=0.35`$ |
| Expected movement of the rest of the tower | $`\bar D`$ | $`D_{\max}=25`$ |
| Residual of the particle that explains the probe best | $`\min_i v_i`$ | 25 |

A probe that is looser than expected does not stop a block whose forecast passes. The limits are options of
`scripts/two_step_loop.py` (`--go-collapse`, `--go-tip`, `--go-place`, `--go-slip`, `--go-move`, `--surprise`).
During a stroke the robot also stops on a force change of 17 N and on a tracking error of 0.08 rad.

### 4. Motion planning and control

<table>
<tr>
<td width="52%"><img src="docs/media/planning_rrt_connect.gif" alt="RRT-Connect trees, shortened path and quintic trajectory in the planning world"></td>
<td width="48%"><img src="docs/media/fig_control_architecture.png" alt="Planning and control architecture"></td>
</tr>
<tr>
<td><sub><b>Planning (simulation).</b> Two RRT-Connect trees grow around the padded tower until they meet; the path is shortened and timed as a quintic trajectory.</sub></td>
<td><sub><b>Architecture.</b> The 1 kHz loop tracks, the supervisor can abort any move, and the camera and the twin close the outer loops.</sub></td>
</tr>
</table>

| Level | What it does |
| --- | --- |
| **Task** | One committed action: which block, which end, push depth (40 % down to 25 %), tool grasp, block grasp and the free slot on top. A candidate counts only if the push line, the grasp and the carry all plan. |
| **Path** | Free moves: OMPL RRT-Connect in the 7-joint space with MuJoCo collision queries, shortened and re-verified. Contact strokes: straight Cartesian lines sampled every 1 mm. Keep-outs: tower box padded by 5 cm, 12 mm for arm links near the tower, self-clearance, the wall. |
| **Trajectory** | Rest-to-rest quintic between consecutive waypoints $`q_0`$ and $`q_1`$: $`q(t)=q_0+(q_1-q_0)\,s(t/t_{\mathrm{f}})`$ with the time scaling $`s(\sigma)=10\sigma^3-15\sigma^4+6\sigma^5`$ of the normalised time $`\sigma`$. The duration $`t_{\mathrm{f}}`$ is the shortest that keeps every joint inside $`\alpha=0.15`$ of the FR3 speed and acceleration limits; the trajectory is sampled at 1 kHz. |
| **Control** | The samples are streamed to the joint-impedance controller at 1 kHz from a real-time process. A supervisor aborts when the commanded and measured joint positions, $`q_{\mathrm{cmd}}`$ and $`q`$, differ by more than 0.08 rad, and stops guarded moves when the estimated external force at the tool, $`F_{\mathrm{ext}}`$, changes by 17 N (push) or 6 to 10 N (placing) within 0.5 s. After any stop the robot plans again from where it really is. |

### 5. Fallback and recovery

<p align="center"><img src="docs/media/fig_fallback_states.png" width="55%" alt="Fallback states"></p>

When a condition fails the system moves through these states: a weaker action (shallower push, another hand
roll), then the backup action (the rod backs out along its logged path and the tool returns to its socket),
then a checked recovery (full rescan, next candidate). A neighbour that was dragged along, a block that
tipped, and a block that came out on top of the target each have their own recovery in the loop. Situations
outside the modelled set end in a hold that waits for the supervisor.

### 6. Cell layout optimised in simulation

Where the tower and the tool socket stand was chosen in the twin before any block was extracted, so that the
arm can reach as many blocks as possible.

<p align="center"><img src="docs/media/fig_placement.png" width="62%" alt="Tower placement by reachable blocks, tool socket by joint travel"></p>

* **Tower.** `scripts/optimize_tower_place.py` moves and turns a reconstructed full tower over a grid of
  distances, lateral offsets and yaw angles. At every place each candidate block (layers 2 to 16) goes through
  the complete reach check of the extraction: the 40 % push line, the far-side grasp with the straight pull,
  and the carry to the top slot. Over 108 placements in two passes the number of reachable blocks ranged
  from 18 to 41. The optimum is 0.38 m in front of the robot base with the tower turned by 45 to 47.5
  degrees; the real tower stands at 0.37 m and 45 degrees. Results: `results/two-step/tower_place_study*.json`.
* **Tool socket.** `scripts/optimize_tool_place.py` tries every spot of a 5 cm grid on the table. A spot
  qualifies if the tool can be picked up there (vertical grasp line, collision-free), its marker can be seen
  from above, it keeps 25 cm from the tower, and the scan tour still plans with the tool standing there.
  Among the qualifying spots, the one with the least joint travel between the tool and the working poses
  at the tower is taken: 0.20 m forward and 0.35 m to the left of the base. Results:
  `results/tool-view/placement_study.json`.
* **Turned tower.** The 45 degree turn also lets the wrist camera read every sticker: with the faces square
  to the robot the far face is never seen ([docs/survey.md](docs/survey.md)).

```bash
python scripts/optimize_tower_place.py --state results/calibration/states/state_170.json
```

```bash
python scripts/optimize_tool_place.py --tower-dist 0.46
```

Both scripts plan real motions for every candidate and need Linux with OMPL.

### 7. How we made it faster

<p align="center"><img src="docs/media/fig_speed.png" width="100%" alt="Time to choose a block and cycle time, normal run against layer-first run"></p>
<p align="center"><sub><b>Normal run against layer-first run</b> (real robot). (a) Time to choose a block; n is the number of selections. (b) Median duration of each part of a cycle; n is the number of cycles.</sub></p>

| Step | Change | Measured effect |
| --- | --- | --- |
| Twin rollout | Layers below the pushed block are welded (they only carry load) and the free-air part of the stroke is trimmed | 7 ms to 0.8 ms per simulation step ([docs/calibration.md](docs/calibration.md), "Speed") |
| Imagination | All candidates under the most likely particle first, then only the best five under four particles | 6.5 min to about 3 min per round (`imagine` in `scripts/two_step_loop.py`) |
| Reach check | Candidates split over parallel processes; the result is cached per scan and planner version | A restart on an unchanged tower skips the check |
| Forecast | Reused when the scan and the belief are unchanged | A restart before the probe skips the imagination |
| Block selection (layer-first) | One random full layer per round; only its six faces are checked and imagined | 576 s to 138 s per selection (medians, `submission/results/planning_times_*.csv`) |
| Layer check | All faces of the drawn layer at once, one process each, instead of front faces then back faces | The check lasts as long as its slowest face, not two stages |
| First reachable go | The first reachable face that passes the go rule is taken; the other checks are cancelled | No time spent on faces that are not needed |
| Placement twin | One process per particle and free slot, started when the layer is drawn and run alongside the face checks | 96 s to 46 s, and off the critical path |
| Carried block | A block that came out on top of the target is restacked from the scan that follows every stack | No extra scan |

Net effect, from `submission/results/cycles.csv`: choosing a block went from 9.8 to 2.5 min per round
(4 times faster), and the full cycle from 26.6 to 15.4 min per block (1.7 times faster). The robot's own
motion, from tool pick-up to the aligned block, takes 8 to 12 min in both runs, and the confirming scan
4 to 6 min.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/fr_jenga/scene.py`, `world.py`, `experiment.py`, `stability.py`, `feasibility.py`, `outcomes.py` | Contact simulator: tower scenes, persistent episodes, the recorder of one action, outcome definitions |
| `src/fr_jenga/survey.py`, `planner.py`, `padding.py`, `scan.py`, `markers.py` | Viewpoint planning for the wrist camera, the MuJoCo collision world, OMPL RRT-Connect, the padded tower keep-out |
| `src/fr_jenga/reconstruct.py`, `reconstruct_export.py`, `reconstruct_sim.py` | Multi-view tower reconstruction from sticker detections and its export to a twin scene |
| `src/fr_jenga/calibration.py` | Twin replay of a real push (`PushSim`, `PushSpec`), rod-tip kinematics, scene from a reconstructed state |
| `src/fr_jenga/extraction.py`, `twostep.py` | Particle belief, imagined probe and extraction, imagined two-step rollout and placement, risk summary |
| `src/fr_jenga/dual.py` | One command stream for the robot and its twin: quintic trajectories at 1 kHz, tracking and force guards |
| `src/fr_jenga/neighbours.py`, `toolgrasp.py`, `hand.py` | Depth check for blocks dragged out of place, tool grasp geometry, Franka Hand model |
| `src/fr_jenga/push_study.py`, `pushability.py`, `placement.py`, `benchmark.py`, `information.py` | Simulation studies: reachability of full pushes, tower placement, candidate and probe pilots |
| `franka/` | Numbered robot scripts, from connection checks (`00`) to the calibration runner (`21_calibrate.py`) and the two-step executor (`23_two_step.py`) |
| `scripts/two_step_loop.py`, `two_step_auto.py`, `run_layer_first_21.sh` | The closed loop, its unattended wrapper, and the saved layer-first run |
| `scripts/calibration_*.py` | Calibration push collection, per-run analysis, CMA-ES fit of the twin |
| `scripts/summarize_sessions.py`, `sim_policy_baselines.py` | Result tables from the logs; simulated policy baselines |
| `scripts/optimize_tower_place.py`, `optimize_tool_place.py` | Cell layout: where the tower and the tool socket stand, chosen in simulation for reach |
| `scripts/make_readme_media.py` | Images and animations of this page (`docs/media/`), made from the report figures and the video clips |
| `scripts/validate*.py`, `benchmark_candidates.py`, `compare_information.py` | Simulator validation and pilots |
| `camera/` | D405 tools: calibration board, intrinsics check, hand-eye calibration, stored calibration (`camera/calibration/`) |
| `Markers/` | Printable sticker sheets (block stickers, tool markers) |
| `hardware/` | CAD of the 3D-printed push tool parts (`locating_rod.STL`, `sleeve.STL`) |
| `configs/` | Scene, survey and benchmark configurations (`survey-real.json` is the real cell) |
| `docs/` | Method notes (calibration, survey, push study, benchmark, validation, FR3 controller), evidence, reproducibility checklist, log index |
| `results/` | Experiment logs: scans, tower states, calibration pushes and fits, extraction sessions |
| `tests/` | Unit and integration tests of the simulator, survey, reconstruction and helpers |
| `vendor/` | Pinned MuJoCo Menagerie clone, created by `scripts/setup.sh` (not tracked) |
| `submission/` | Report, video, contribution statement, derived result tables |

## Requirements

**Hardware (robot runs only).**

* Franka FR3 (system 5.10) with the Franka Hand, controlled over FCI at `172.16.0.2`.
* Intel RealSense D405 mounted on the hand (intrinsics and hand-eye in `camera/calibration/`).
* A push tool (40 mm handle cube with a 200 mm rod) standing in a fixed socket, with ArUco marker 200 on top.
* 54 blocks of 152 x 50 x 30 mm with a 20 mm ArUco sticker (`DICT_5X5_250`) on each end face: 108 stickers,
  sheets in `Markers/`.
* A Linux x86_64 PC with real-time permission for the control process (`ulimit -r` prints 99; see
  `franka/README.md`). Without it the loop still runs, at normal priority, and is more exposed to timing
  reflexes when the machine is loaded.
* Optional: an Azure Kinect as an external camera for recording sessions.

**Software.** Python 3.11; MuJoCo 3.13.0; NumPy 2.4.6; SciPy 1.17.1; Matplotlib 3.11.2;
opencv-contrib-python 4.14.0.94; and, on Linux x86_64 only, OMPL 2.0.1, pylibfranka 0.21.3,
franky-control 2.0.0 and pyrealsense2 2.59.1. All are pinned in `requirements-lock.txt` and installed
through `environment.yml`; the Menagerie FR3 model is pinned by commit in `vendor-revisions.json`.

The CMA-ES fit uses the `cma` Python package, which is not in the lock file: install it with
`pip install cma` before running `scripts/calibration_fit_cma.py`.

The simulator, the twin rollouts and every analysis script run on Linux and macOS. Motion planning (OMPL),
the camera and the robot code need Linux x86_64.

## Install

```bash
git clone https://github.com/IbrahimXXs/FR3-Jenga
cd FR3-Jenga
bash scripts/setup.sh        # Miniconda and Git must be on PATH; clones the pinned Menagerie model, creates the env
conda activate fr-jenga
```

## Run without a robot

```bash
pytest -q                                                   # simulator, survey, reconstruction tests
python scripts/validate.py --output results/new-validation --include-fr3
python scripts/validate_world.py --output results/new-world-validation
python scripts/summarize_sessions.py                        # every reported real-robot number, from the logs
```

`summarize_sessions.py` prints the decision counts, stacked blocks, tower movement, cycle times and twin
fit errors, and writes `submission/results/summary.json` and one CSV per table. It takes a few seconds.

**Twin fit on the logged pushes.** The stored fits are in `results/calibration/fit/`. To run the per-block
fit with the held-out protocol again on the same 69 pushes (later probe runs are also in
`results/calibration/runs/`, so the pushes are named explicitly):

```bash
pip install cma
RUNS=$(python -c "import json; f=json.load(open('results/calibration/fit/fit_position_holdout/best.json')); print(','.join(r['run'] for r in f['train'] + f['validation']))")
python scripts/calibration_fit_cma.py --only "$RUNS" --key position --protocol repeat-holdout --diagonal --tag holdout_repro
```

It reports the force and displacement errors on the 58 training and 11 held-out pushes and writes
`results/calibration/fit/holdout_repro/`. Thirty generations of 14 candidates take a few hours on 16 cores.

**Simulated policy baselines** (random, top-down, nominal twin, calibrated twin without and with the probe):

```bash
python scripts/sim_policy_baselines.py --layers 9 16 --belief-particles 8 --shuffled 6 --workers 8
```

About 1.5 h on 8 cores; rollouts are cached in `results/sim_baselines/state_231/rollouts.jsonl`, the table
is written to `results/sim_baselines/state_231/summary.json`.

**Figures and paper.**

```bash
python submission/report/figures/make_figures.py
cd submission/report && tectonic main.tex
```

## Run on the robot

Before either run:

* FCI is active in Desk, the brakes are open, and the stop button is within reach of the supervising operator.
* The push tool stands in its socket and the hand is empty.
* The tower is built with the numbered blocks in the calibration order (each block keeps its own calibrated
  parameters). With `--new-tower` the first scan is checked against that order, and the run stops before
  touching anything if more than two blocks are out of place.
* The hand is cool: a block starts only with the gripper at 50 °C or less; the loop waits otherwise.
* The wrist-camera cable is routed without slack. A slack cable can touch the stacked blocks.

Both runs write to `results/extraction/<session>/`:

| File | Contents |
| --- | --- |
| `run.log` | One time-stamped line per step: scan, reach, forecast table, chosen block, probe, decision, outcome |
| `log.jsonl` | The same as structured events: `forecast`, `probe`, `decision`, `extraction`, `stacked`, and the neighbour checks |
| `belief.json`, `belief_at_start_*.json` | The session's copy of the particle belief, and its state at every start of the loop |
| `status.json`, `summary.json` | Current phase, and the outcome of the last loop |
| `robot.log`, `two_step_m<marker>_<time>.log` | Output of the robot process for each block |

Scans go to `results/scan-data-<tag>/`, reconstructed tower states to `results/calibration/states/`, and the
logged probe strokes to `results/calibration/runs/`.

**Pause and resume.** To pause, create an empty file named `stop_request` in the session folder
(`touch results/extraction/<session>/stop_request`). The loop stops at the next safe point, with the tool in
its socket. To resume, remove or rename that file and start the same command again without `--new-tower`;
the session's belief, its no-go list and its count of stacked blocks carry over.

**Recording (optional).** `python scripts/session_recorder.py --out results/recordings/<session>` records the
external camera in 30-minute pieces. Recordings stay on the lab PC; they are not in the repository.

### Normal run

```bash
python scripts/two_step_auto.py --session <name> [--new-tower]
```

The most thorough run. Each round:

1. Full scan tour and reconstruction.
2. Reach check of every candidate face of the tower (layers 2 to 16, both ends of each block), in parallel
   processes: the push line, the grasp of the far end and the carry to the top slot must all plan.
3. Imagination of every reachable candidate under the most likely particle, then of the best five under four
   particles. The lowest-risk block that passes the go rule is chosen.
4. The placement twin picks the slot and the set-down on top.
5. Tool pick-up, 10 mm probe, belief update over the 16 particles, GO or NO-GO.
6. GO: push to 40 %, tool back, grasp, pull, carry, place, align, confirm. NO-GO: tool back, block left out.
7. Full rescan; the next round starts from the new state.

The run ends when no reachable block passes the go rule, when a block is missing from a scan, or on a
`stop_request`. `two_step_auto.py` is the unattended wrapper around `scripts/two_step_loop.py`: after a
stop that left the robot safe (hand empty, tool seen in its socket) it restarts the loop with a fresh scan,
at most five times (`--max-restarts`); all other options are passed on to the loop.

### Quick run (layer-first)

```bash
scripts/run_layer_first_21.sh <session> [--new-tower]
```

This is `two_step_auto.py --layer-first --max-blocks 21`. It uses the same pipeline, checks and recoveries
as the normal run, with a faster way of choosing a block:

1. While some allowed layer still holds all three blocks, one such layer is drawn at random each round.
2. All six faces of that layer are reach-checked at once, one process each. Each face that comes back
   reachable is imagined immediately; the first one that passes the go rule is taken and the remaining
   checks are cancelled. The placement twin runs at the same time on its own process pool.
3. If no block of the drawn layer passes, another full layer is drawn.
4. Probe, decision, extraction and rescan are as in the normal run.

Each full layer gives one block (15 at most); after that, rounds choose among all blocks as in the normal
run. The run stops after 21 blocks stacked in the session, counted across restarts. The layer draw can be
fixed with `--layer-seed`; every drawn layer is written to `run.log`.

## Submission index

| Item | File |
| --- | --- |
| Final report (IEEE format) | [submission/G4_Final_Report.pdf](submission/G4_Final_Report.pdf) |
| Demonstration video | [submission/G4_Demo_Video.mp4](submission/G4_Demo_Video.mp4) |
| Individual contribution statement | [submission/G4_Individual_Contributions.pdf](submission/G4_Individual_Contributions.pdf) (same text: [.md](submission/G4_Individual_Contributions.md)) |
| Reproducibility checklist | [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) |
| Index of the experiment logs | [docs/EXPERIMENT_LOGS.md](docs/EXPERIMENT_LOGS.md) |
| Derived result tables | [submission/results/](submission/results/) |
| Map of the five required items | [submission/README.md](submission/README.md) |

## Reproducing the reported results

| Reported result | Command | Output |
| --- | --- | --- |
| Probes, GO and NO-GO counts and reasons | `python scripts/summarize_sessions.py` | `submission/results/decisions.csv`, `summary.json` |
| Blocks restacked, collapses, tower movement | same | `summary.json`, `tower_movement.csv` |
| Cycle time per block, both runs | same | `cycles.csv` |
| Time to choose a block, both runs | same | `planning_times_normal.csv`, `planning_times_layer_first.csv` |
| Twin fit errors (start values, global parameters, per-build and per-block deficits) | same (reads the stored fits) | `summary.json` (`calibration`), `calibration_pushes.csv` |
| Twin fit from the raw pushes | `scripts/calibration_fit_cma.py` as above | `results/calibration/fit/<tag>/best.json`, `history.json` |
| Simulated policy baselines | `scripts/sim_policy_baselines.py` as above | `results/sim_baselines/state_231/summary.json` |
| Cell layout (tower and tool socket placement) | `scripts/optimize_tower_place.py`, `scripts/optimize_tool_place.py` as above | `results/two-step/tower_place_study*.json`, `results/tool-view/placement_study.json` |
| Full-push reachability and outcome study (simulation) | `fr-jenga push-study --placement 0.60 0.0 45` | `results/push-study/`, [docs/push-study.md](docs/push-study.md) |
| Candidate-removal pilot (simulation) | `python scripts/benchmark_candidates.py --config configs/benchmark-pilot.json --workers 6 --output results/benchmark-pilot-new` | [docs/evidence/benchmark/report.md](docs/evidence/benchmark/report.md) |
| Simulator validation | `python scripts/publish_validation.py` | [docs/evidence/validation/summary.md](docs/evidence/validation/summary.md) |
| Report figures | `python submission/report/figures/make_figures.py` | `submission/report/figures/` |
| Images and animations of this page | `python scripts/make_readme_media.py` | `docs/media/` |

The real-robot numbers come from logged sessions and reproduce exactly from the logs. Running the robot
again produces a new sample, not the same numbers. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Third-party code and assets

Not ours:

* MuJoCo (physics and collision queries).
* MuJoCo Menagerie FR3 and Franka Hand models (Apache-2.0), pinned to commit
  `822c2d8f877dd166c5b7d3c9f7e3c3b6589473b7`; cloned by `scripts/setup.sh` into `vendor/`.
* OMPL (RRT-Connect and path simplification).
* libfranka through pylibfranka and franky (robot interface).
* OpenCV ArUco (sticker detection, camera calibration), pyrealsense2 (camera driver).
* The `cma` package (CMA-ES optimizer).
* NumPy, SciPy, Matplotlib.

Everything else in `src/`, `franka/`, `scripts/` and `camera/` is our own work. No external dataset and no
pretrained model is used. All data were collected by us on our robot and are in `results/`.

## Submitted code version

Branch `main`, tag `rob8501-final`. The development history before the submission is on branch
`franka-fr3-control`, together with our internal working notes.

## People and the robot

A supervising operator starts and pauses a session, keeps the stop button at hand, and checks before a run
that the wrist-camera cable has no slack. Early in development we occasionally stepped in while the
uncertainties were being characterised; the final pipeline detects them and recovers from them itself.

---

## Simulator reference

<details>
<summary>Contact simulator: scenes, actions, outcomes, logs and validation (click to expand)</summary>

The repository also contains the contact simulator the project started from: one block and a pusher, a small
stack, the 54-block tower, and the same action driven by a tool on the simulated FR3. Its nominal parameters
are not the calibrated twin's; the calibrated twin is built from a reconstructed state by
`fr_jenga.calibration.scene_from_state`.

```bash
fr-jenga run --config configs/single.json --viewer
fr-jenga run --scene single --probe-only
fr-jenga run --config configs/stack.json --viewer
fr-jenga run --config configs/tower.json --probe-only --viewer
fr-jenga run --config configs/fr3.json --viewer
fr-jenga episode --config configs/episode.json
fr-jenga survey --config configs/survey-real.json     # viewpoint plan for the real camera mount
fr-jenga push-study --placement 0.60 0.0 45           # full-push study for one tower pose
```

Omit `--viewer` for headless runs. Each run creates a time-stamped directory in `results/`; `--output`
selects one explicitly, and existing trial artifacts are never overwritten. A valid unsuccessful experiment
returns exit code 0; a numerical failure or an invalid setup returns 2.

### Scenes and actions

Each block is a rigid body with a free joint. A stack has three blocks per layer with alternating long-axis
orientation; `--scene tower` creates 18 layers and 54 blocks. Names are `block_LL_S` with zero-based layer
`LL` and slot `S`. Units are metres, kilograms, seconds, newtons and radians. `tower_xy` and `tower_yaw` set
the assembly pose; the robot base pose is an independent setting.

| Action setting | Meaning |
| --- | --- |
| `target` | Block name, e.g. `block_08_1` |
| `side` | Tower-local face; with zero tower yaw, `-x` pushes toward +x (`--side=-x` syntax) |
| `speed` | Reference speed in m/s |
| `max_travel` | Maximum commanded tool travel after first contact, in m |
| `force_limit` | Bounded actuator or Cartesian force command in N |
| `probe_travel` | Initial bounded contact probe, default 0.001 m |
| `probe_only` | Withdraw after the probe instead of continuing |
| `timeout` | Approach, probe and push budget; withdrawal and settling have separate time |
| `settle_time` | Simulated settling after withdrawal, default 2 s |

Even layers accept x faces and odd layers y faces; only pushing on an end face is implemented.

### Persistent episodes

`World` owns one model and one simulator state; only `World.reset()` builds and settles an assembly.

| Operation | Behaviour |
| --- | --- |
| `reset(scene_config)` | Build one world, initialise the robot once, require a stable tower |
| `observe(visible_blocks=...)` | Copied pose, encoder and tool-force measurements (idealised sensor model) |
| `execute(Primitive("probe", action))` | Approach and probe, hold at the probe endpoint |
| `execute(Primitive("push", action))` | Approach, probe, push, withdraw, settle |
| `execute(Primitive("withdraw"))` | Withdraw with the previous tool frame, then settle |
| `save_state()` / `restore_state(state)` | In-memory snapshots for controlled comparisons |
| `valid_candidates(template, targets=...)` | Remaining blocks and feasible end-face approaches, without changing physics |

The FR3 feasibility filter checks a sampled joint approach, the contact stroke and the withdrawal on copied
simulator data; it rejects unreachable poses, joint-limit violations and unintended collisions. Collapse and
disturbance are monitored through transit, contact, withdrawal and settling, and failures are latched in a
journal: a collision, collapse, disturbance, numerical failure, failed transit or incomplete withdrawal
requires a reset or an explicit restore before another action. See [docs/fr3.md](docs/fr3.md).

### Contact and completion

Contact pairs define `block_block_friction`, `block_table_friction` and `block_tool_friction` explicitly
(sliding, torsional, rolling). Initial settling requires every block below velocity and pose-change
thresholds over a 0.25 s window. Contact resistance is the MuJoCo contact force on the tool in the world
frame, logged separately from actuator commands. Full removal requires the target's projected box to clear
the settled tower footprint by 2 mm with no target-neighbour contact, checked again after withdrawal.
See [docs/contact_parameters.md](docs/contact_parameters.md).

| Outcome | Definition |
| --- | --- |
| `successful_removal` | Full clearance survives withdrawal; all blocks settle |
| `force_limited_abort` | Sustained contact resistance or actuator saturation |
| `timeout` | Active budget or the settling check after removal fails |
| `withdrawal_timeout` | The tool fails to return; recovery required |
| `transit_failed` | Transit exceeds its budget; recovery required |
| `collapse` | A non-target block drops more than max(8 mm, 0.6 block height) or tilts more than 25 degrees |
| `numerical_failure` | Nonfinite state, a MuJoCo warning, or an automatic simulation reset |
| `probe_complete` | The bounded probe ends; no removal claimed |
| `travel_limit` | Maximum commanded travel reached before full clearance |
| `disturbance_abort` | A non-target block translates horizontally more than 25 mm |
| `no_contact` | The approach search ends without target contact |
| `initialization_rejected` | The assembly is unstable, collapsed or initially nonfinite; no action starts |
| `trajectory_rejected` | The approach, stroke or withdrawal is unreachable or colliding |
| `collision_abort` | Unexpected robot or tool contact during execution |
| `withdrawal_complete` | An explicit withdrawal primitive finishes |

### Logs and visualisation

Each simulator trial contains `summary.json` (stopping reasons, failure history, peaks, settings),
`trace.csv` (100 Hz tool pose, force, target and neighbour displacements), `states.npz` (sampled state and
every block's pose), `scene.xml`, `metadata.json` (units, versions, Menagerie revision), `source.zip` (the
Python source with hashes) and `trace.png`. Peak forces and thresholds are evaluated at every physics step.

```bash
fr-jenga replay results/my-trial --speed 2
MUJOCO_GL=egl fr-jenga render results/my-trial --time 5
```

### Validation and pilots

```bash
pytest -q
python scripts/validate.py --output results/new-validation --include-fr3
python scripts/validate_world.py --output results/new-world-validation
python scripts/publish_validation.py
python scripts/benchmark_candidates.py --workers 6 --output results/candidate-run
python scripts/compare_information.py --output results/information-run
```

The validation runner saves representative traces and a 1 ms against 0.5 ms time-step comparison; the
published evidence is in [docs/evidence/validation/summary.md](docs/evidence/validation/summary.md). These
are numerical regressions of the simulator, not a validation against real blocks. The candidate pilot
(20 six-layer assemblies, six candidates each) and the matched-probe information pilot are described in
[docs/benchmark.md](docs/benchmark.md), with results in [docs/evidence/benchmark/report.md](docs/evidence/benchmark/report.md)
and [docs/evidence/information/report.md](docs/evidence/information/report.md). The wrist-camera survey and the
full-push study are in [docs/survey.md](docs/survey.md) and [docs/push-study.md](docs/push-study.md); the
calibration of the twin against real pushes is in [docs/calibration.md](docs/calibration.md).

Sources: [Menagerie FR3](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3),
[MuJoCo modeling and contact parameters](https://mujoco.readthedocs.io/en/stable/modeling.html),
[MuJoCo Python interface](https://mujoco.readthedocs.io/en/stable/python.html).

</details>
