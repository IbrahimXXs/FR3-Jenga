# Wrist-camera survey

Tower: 152 x 50 x 30 mm blocks, 54 blocks, 108 markers (20 mm, DICT_5X5_250).
Tower base centre in the robot base frame: x = 0.600 m, y = 0.000 m, z = 0.000 m; yaw 45 deg.
Camera: 1280x720, 58.68 deg vertical FOV, range 0.10-0.45 m, incidence <= 60 deg, marker >= 24 px.

## Reachability

* Candidate camera poses tried: 3240; reachable and collision-free: 1211.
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

* Predicted readable markers actually decoded: 249 / 249.
* Marker pose from `solvePnP` vs truth: position median 1.39 mm, 95th pct 8.66 mm; rotation median 0.49 deg, 95th pct 2.26 deg.
* Ideal pinhole render of the sticker textures: no sensor noise, blur or lighting variation.

## Viewpoints (tour order from the HOME posture)

| # | route | camera x, y, z in base [m] | markers | q1..q7 [rad] |
| --- | --- | --- | --- | --- |
| 0 | planned | 0.403, -0.314, 0.139 | 27 | -0.717 +0.836 -0.331 -1.912 +1.112 +0.969 -0.521 |
| 1 | direct | 0.323, -0.276, 0.139 | 27 | -0.483 +0.724 -0.615 -2.394 +1.414 +0.984 -0.724 |
| 2 | direct | 0.689, -0.235, 0.367 | 12 | -0.653 +0.903 +0.063 -1.144 +1.395 +0.953 +0.337 |
| 3 | direct | 0.689, -0.235, 0.427 | 9 | -0.680 +0.831 +0.108 -1.138 +1.428 +0.959 +0.436 |
| 4 | direct | 0.654, -0.270, 0.247 | 17 | -0.666 +1.084 -0.030 -1.097 +1.310 +0.887 +0.146 |
| 5 | direct | 0.654, -0.270, 0.187 | 17 | -0.662 +1.224 -0.038 -0.990 +1.294 +0.896 +0.104 |
| 6 | direct | 0.689, -0.230, 0.162 | 9 | -0.496 +1.106 -0.135 -1.087 +1.095 +1.226 -0.013 |
| 7 | direct | 0.689, -0.198, 0.171 | 6 | -0.447 +1.345 -0.088 -0.617 +0.889 +1.430 -1.386 |
| 8 | planned | 0.689, 0.198, 0.141 | 6 | +0.298 +1.018 +0.170 -1.057 -0.998 +1.504 -0.113 |
| 9 | direct | 0.653, 0.266, 0.132 | 9 | +0.559 +1.267 +0.047 -0.709 -1.120 +1.154 -0.187 |
| 10 | direct | 0.689, 0.198, 0.501 | 9 | +0.967 +0.677 -0.812 -1.068 -0.462 +1.329 +0.963 |
| 11 | direct | 0.323, 0.277, 0.229 | 27 | +0.835 +0.497 +0.244 -2.208 -1.470 +1.199 -1.215 |
| 12 | direct | 0.359, 0.312, 0.229 | 27 | +0.909 +0.580 +0.146 -2.047 -1.499 +1.234 -1.296 |
| 13 | direct | 0.654, 0.270, 0.338 | 16 | -1.757 -1.534 +1.624 -1.258 -0.216 +1.420 +0.815 |
| 14 | direct | 0.654, 0.271, 0.278 | 17 | -1.780 -1.534 +1.748 -1.229 -0.240 +1.388 +0.927 |
| 15 | direct | 0.654, 0.316, 0.259 | 14 | -1.771 -1.373 +1.723 -1.248 +0.392 +1.480 +0.946 |
