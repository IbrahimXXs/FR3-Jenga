# Individual Contribution Statement

**ROB8501 - Final Project Submission - G4**

**Project:** Towards Autonomous Jenga Manipulation: probe-then-extract with a calibrated digital twin and a
predictive safety filter on a Franka FR3.

**Group 4:** Ibrahim Alsarraj (project lead), Yuhao Wang, Ali Alghfeli.

The three members contributed equally, one third each. Ibrahim Alsarraj led the project. Each member owned
one part of the system from method to report, and all three worked together on the robot sessions.

## Contributions by area

| Area | Ibrahim Alsarraj (lead) | Yuhao Wang | Ali Alghfeli |
| --- | --- | --- | --- |
| **Methods** | System architecture; the two-step extraction (probe, push 40 %, grasp, pull, restack); fallback states and recovery logic; the layer-first selection | Viewpoint planning for the wrist camera; multi-view tower reconstruction; planning formulation: collision world, padded keep-outs, reach checks | Digital-twin model with per-block thickness deficits; particle belief and the probe update; the go rule and its limits |
| **Implementation** | Real-robot control stack: 1 kHz joint-impedance trajectory streaming, force and tracking guards; the closed-loop pipeline, its unattended wrapper and the layer-first fast run; integration of all modules | Camera intrinsics and hand-eye calibration tools; ArUco survey; reconstruction code; OMPL RRT-Connect integration; tower and tool placement studies | Push replay in the twin; CMA-ES fit and held-out protocols; imagined rollouts and risk summary; simulated policy baselines; scripts that derive the result tables |
| **Experiments** | Coordinated and ran the extraction sessions on the robot; speed-up experiments of the layer-first run | Scan and reconstruction experiments; reachability and placement studies; simulation benchmark and simulator validation | Calibration push experiments on two tower builds; held-out validation of the twin; baseline and ablation runs |
| **Analysis** | Cycle-time and speed-up analysis; safety analysis of guards and fallbacks | Reconstruction accuracy and reachability analysis; comparison with prior work | Metrics, baselines, ablations and failure analysis; analysis of the safety filter's decisions |
| **Report** | Report structure and editing; system and safety sections; demonstration video | Related-work survey; perception and motion-planning sections | Results and limitations sections; reproducibility materials |

## Per member

**Ibrahim Alsarraj (project lead, one third).** Ibrahim defined the overall architecture and integrated the
modules into one system. He built the real-robot control stack: the 1 kHz joint-impedance trajectory
streaming, the force and tracking guards, and the recovery and fallback states. He wrote the closed-loop
two-step extraction pipeline and the layer-first fast run, and coordinated and ran the robot sessions. In the
report he was responsible for the structure, the system and safety sections, and the demonstration video.

**Yuhao Wang (one third).** Yuhao was responsible for perception and motion planning. He did the camera
intrinsics and hand-eye calibration, the ArUco survey and viewpoint planning, and the multi-view tower
reconstruction. He integrated OMPL RRT-Connect with the MuJoCo collision world and the padded keep-outs, and
wrote the reach checks and the tower and tool placement studies. He ran the simulation benchmark and the
simulator validation, surveyed the related work, and wrote the planning and perception sections of the report.

**Ali Alghfeli (one third).** Ali was responsible for the digital twin and the evaluation. He ran the
calibration push experiments, the CMA-ES fits and their held-out validation, and built the particle belief,
the probe update and the go-rule limits. He defined the metrics, baselines and ablations, did the failure
analysis and the simulated policy baselines, and wrote the results and limitations sections of the report
and the reproducibility materials.

**All three members.** Experiment sessions on the robot, the weekly design decisions, and review of the code
and of the report.

## Confirmation

We confirm that this statement describes our contributions accurately and that the work was shared equally.

| Name | Signature |
| --- | --- |
| Ibrahim Alsarraj | ____________________ |
| Yuhao Wang | ____________________ |
| Ali Alghfeli | ____________________ |
