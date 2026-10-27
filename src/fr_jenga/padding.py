"""Keep-out boxes that follow the tower's rotated footprint.

The planner's ``keep_out`` boxes are axis-aligned. A tower turned by 45 or 130 degrees inside one big axis-aligned box would be
padded by 0.2 m on its faces instead of the intended distance, so the padded footprint (a square turned by the tower yaw) is cut into
vertical slices and each slice becomes one box. The union contains the padded square and exceeds it by well under a centimetre.
"""

from __future__ import annotations

import math


def _y_range_at(poly, x):
    ys = []
    for (xa, ya), (xb, yb) in zip(poly, poly[1:] + poly[:1]):
        if (xa - x) * (xb - x) <= 0 and xa != xb:
            ys.append(ya + (yb - ya) * (x - xa) / (xb - xa))
    return ys


def padded_tower_boxes(cx: float, cy: float, yaw: float, half_side: float, pad: float, top: float, slices: int = 16):
    """(x, y, z, half x, half y, half z) boxes around a square tower (``half_side`` = half the footprint side) turned by ``yaw``,
    padded by ``pad`` metres on every side, from the table (z = 0) up to ``top``."""
    h = half_side + pad
    c, s = math.cos(yaw), math.sin(yaw)
    poly = [(cx + c * sx * h - s * sy * h, cy + s * sx * h + c * sy * h) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    x_min, x_max = min(p[0] for p in poly), max(p[0] for p in poly)
    boxes = []
    for i in range(slices):
        x0, x1 = x_min + (x_max - x_min) * i / slices, x_min + (x_max - x_min) * (i + 1) / slices
        ys = _y_range_at(poly, x0) + _y_range_at(poly, x1) + [p[1] for p in poly if x0 <= p[0] <= x1]
        y0, y1 = min(ys), max(ys)
        boxes.append(((x0 + x1) / 2, (y0 + y1) / 2, top / 2, (x1 - x0) / 2, max((y1 - y0) / 2, 1e-3), top / 2))
    return boxes
