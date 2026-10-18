# Wrist-camera survey

Tower: 152 x 50 x 30 mm blocks, 54 blocks, 108 markers (20 mm, DICT_5X5_250).
Tower base centre in the robot base frame: x = 0.500 m, y = 0.000 m, z = 0.000 m; yaw 45 deg.
Camera: 1280x720, 58 deg vertical FOV, range 0.10-0.45 m, incidence <= 60 deg, marker >= 24 px.

## Reachability

* Candidate camera poses tried: 3240; reachable and collision-free: 1199.
* Markers readable from at least one reachable pose: **108 / 108**.
* Blocks with at least one readable marker: **54 / 54**.
* Selected viewpoints: **16**; markers read at least once: 108, at least 2 times: 108; blocks covered: 54.
* Tour legs needing an intermediate waypoint that is also blocked: 0.

| Face | markers | readable from a reachable pose | read by selection |
| --- | --- | --- | --- |
| -x | 27 | 27 | 27 |
| +x | 27 | 27 | 27 |
| -y | 27 | 27 | 27 |
| +y | 27 | 27 | 27 |

## Render check (OpenCV on MuJoCo renders)

* Predicted readable markers actually decoded: 251 / 251.
* Marker pose from `solvePnP` vs truth: position median 2.26 mm, 95th pct 10.54 mm; rotation median 0.97 deg, 95th pct 3.82 deg.
* Ideal pinhole render of the sticker textures: no sensor noise, blur or lighting variation.

## Viewpoints (tour order from the HOME posture)

| # | route | camera x, y, z in base [m] | markers | q1..q7 [rad] |
| --- | --- | --- | --- | --- |
| 0 | direct | 0.191, 0.195, 0.548 | 22 | +0.604 -1.207 +0.440 -2.774 -0.883 +2.026 -1.670 |
| 1 | direct | 0.156, 0.160, 0.548 | 22 | +1.466 -1.177 +0.094 -2.784 -1.203 +1.314 -1.460 |
| 2 | direct | 0.260, 0.169, 0.102 | 6 | +0.884 +0.350 +0.108 -2.702 -1.353 +1.777 -1.656 |
| 3 | direct | 0.481, 0.301, 0.102 | 9 | +0.553 +0.967 +0.297 -1.474 -0.963 +1.197 -1.984 |
| 4 | direct | 0.554, 0.363, 0.278 | 18 | +0.602 +1.032 +0.402 -0.933 -1.211 +0.860 -2.393 |
| 5 | direct | 0.555, 0.369, 0.259 | 23 | +0.910 +1.272 -0.178 -0.727 -1.212 +0.794 -1.155 |
| 6 | direct | 0.589, 0.327, 0.398 | 23 | +0.673 +0.916 +0.156 -0.832 -1.196 +0.886 -1.109 |
| 7 | planned | 0.651, -0.188, 0.231 | 9 | -0.288 +0.979 -0.281 -0.997 +0.842 +1.179 -0.885 |
| 8 | direct | 0.589, -0.231, 0.102 | 6 | -0.483 +1.060 -0.169 -1.282 +1.074 +1.288 -0.956 |
| 9 | direct | 0.553, -0.363, 0.368 | 18 | -0.715 +0.928 -0.202 -0.873 +1.150 +0.841 -0.570 |
| 10 | direct | 0.554, -0.363, 0.428 | 18 | -0.757 +0.926 -0.150 -0.746 +1.212 +0.794 -0.416 |
| 11 | direct | 0.589, -0.231, 0.522 | 9 | -0.538 +0.569 -0.159 -1.127 +1.243 +0.959 -0.344 |
| 12 | direct | 0.589, -0.235, 0.487 | 6 | -0.728 +0.628 +0.097 -1.296 +1.465 +0.924 -0.309 |
| 13 | direct | 0.186, -0.197, 0.139 | 27 | -1.014 +0.465 -0.396 -2.776 +1.390 +1.236 -0.099 |
| 14 | planned | 0.518, 0.302, 0.072 | 8 | +0.923 +1.101 -0.255 -1.320 -0.646 +1.402 +0.936 |
| 15 | planned | 0.374, -0.385, 0.079 | 27 | -1.640 +1.271 +0.690 -1.531 +0.529 +1.365 -2.367 |
