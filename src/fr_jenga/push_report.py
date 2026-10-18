"""Figures and the HTML report for the push / placement study."""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402

GREEN, AMBER, PURPLE, DARKRED, RED, GREY = "#43a047", "#fb8c00", "#8e24aa", "#b71c1c", "#e57373", "#bdbdbd"

# Outcome category -> (colour, legend text)
OUTCOMES = {
    "success": (GREEN, "pushed all the way out (simulated)"),
    "drag": (AMBER, "reachable, but pushing drags neighbouring blocks > 25 mm"),
    "force": (PURPLE, "reachable, but the force limit stops the push"),
    "collapse": (DARKRED, "reachable, but the tower collapses"),
    "other": ("#ffd54f", "reachable, other physical failure"),
    "collision": (RED, "arm / tool collides along the stroke"),
    "unreachable": (GREY, "tool pose unreachable for the arm"),
}


def kinematic_outcome(row: dict[str, Any]) -> str:
    if row.get("feasible"):
        return "feasible"
    return "unreachable" if row.get("reason") == "unreachable" else "collision"


def outcome(kinematic: dict[str, Any], physical: dict[str, Any] | None) -> str:
    """Final category of one push, from the kinematic row and (if run) its physical trial."""
    kind = kinematic_outcome(kinematic)
    if kind != "feasible":
        return kind
    if physical is None:
        return "feasible"
    if physical.get("success"):
        return "success"
    reason = physical.get("termination_reason") or ""
    if reason in ("disturbance_abort",):
        return "drag"
    if reason in ("force_limited_abort",):
        return "force"
    if reason in ("collapse",):
        return "collapse"
    return "other"


def _png(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


def save(fig, path: Path) -> str:
    fig.savefig(path, dpi=130, bbox_inches="tight")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


def _grid(records: list[dict[str, Any]], getter) -> tuple[list[float], list[float], np.ndarray]:
    distances = sorted({r["placement"]["distance"] for r in records})
    yaws = sorted({r["placement"]["yaw_deg"] for r in records})
    grid = np.full((len(yaws), len(distances)), np.nan)
    for r in records:
        grid[yaws.index(r["placement"]["yaw_deg"]), distances.index(r["placement"]["distance"])] = getter(r)
    return distances, yaws, grid


def placement_heatmaps(records: list[dict[str, Any]], best: dict[str, Any], path: Path) -> str:
    """Distance x yaw maps of every placement score (tower centred on the robot's x axis)."""
    records = [r for r in records if abs(r["placement"]["lateral"]) < 1e-9]
    panels = [("Blocks pushable (of 54)", lambda r: r["push"]["blocks_pushable"], 54),
              ("End-face pushes feasible (of 108)", lambda r: r["push"]["feasible_pushes"], 108),
              ("Markers readable by the wrist camera (of 108)", lambda r: r["camera"]["markers_readable_from_some_reachable_pose"], 108),
              ("Combined score (mean of three fractions)", lambda r: r["score"], 1.0)]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    for ax, (title, getter, top) in zip(axes, panels):
        distances, yaws, grid = _grid(records, getter)
        image = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=top)
        ax.set_xticks(range(len(distances)), [f"{d:.2f}" for d in distances], fontsize=8)
        ax.set_yticks(range(len(yaws)), [f"{y:g}" for y in yaws])
        ax.set_xlabel("tower centre in front of robot base [m]")
        ax.set_ylabel("tower yaw [deg]")
        ax.set_title(title, fontsize=10)
        for (j, i), value in np.ndenumerate(grid):
            if not np.isnan(value):
                ax.text(i, j, f"{value:.2f}" if top == 1.0 else f"{value:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if value < 0.6 * top else "black")
        bp = best["placement"]
        if abs(bp["lateral"]) < 1e-9 and bp["distance"] in distances and bp["yaw_deg"] in yaws:
            ax.add_patch(Rectangle((distances.index(bp["distance"]) - 0.5, yaws.index(bp["yaw_deg"]) - 0.5), 1, 1,
                                   fill=False, ec="red", lw=2.5))
        fig.colorbar(image, ax=ax, fraction=0.046)
    fig.suptitle("Tower placement sweep (red box: best overall)", fontsize=12)
    fig.tight_layout()
    return save(fig, path)


def refinement_figure(records: list[dict[str, Any]], best: dict[str, Any], path: Path) -> str:
    """Score of the refinement placements around the best coarse ones, versus lateral offset."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    groups: dict[tuple, list] = {}
    for r in records:
        p = r["placement"]
        groups.setdefault((p["distance"], p["yaw_deg"]), []).append((p["lateral"], r["score"]))
    for (distance, yaw), points in sorted(groups.items()):
        points.sort()
        ax.plot([p[0] for p in points], [p[1] for p in points], "o-", label=f"d={distance:.2f} m, yaw {yaw:g} deg")
    bp = best["placement"]
    ax.plot(bp["lateral"], best["score"], "r*", ms=16, label="best")
    ax.set_xlabel("tower offset to the robot's left [m]")
    ax.set_ylabel("combined score")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Lateral offset and yaw refinement")
    return save(fig, path)


def _cells(ax, rows_by_key: dict[tuple, dict[str, Any]], num_layers: int, color_of, text_of=None) -> None:
    """Draw the tower as 18 rows x 3 slots; each cell split into the two end-face pushes."""
    for layer in range(num_layers):
        axis = "x" if layer % 2 == 0 else "y"
        for slot in range(3):
            block = f"block_{layer:02d}_{slot}"
            for half, sign in enumerate("-+"):
                row = rows_by_key.get((block, sign + axis))
                color = color_of(row) if row else "white"
                ax.add_patch(Rectangle((slot + half * 0.5 - 0.5 + 0.02, layer - 0.45), 0.46, 0.9, color=color, lw=0))
                if text_of and row:
                    text = text_of(row)
                    if text:
                        rgb = matplotlib.colors.to_rgb(color)
                        dark = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] < 0.5
                        ax.text(slot + half * 0.5 - 0.27 + 0.02, layer, text, ha="center", va="center", fontsize=5.5,
                                color="white" if dark else "black")
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-0.6, num_layers - 0.4)
    ax.set_yticks(range(num_layers))
    ax.set_xticks(range(3), ["slot 0", "slot 1", "slot 2"])
    ax.set_ylabel("layer (0 = bottom)")
    for layer in range(num_layers):
        ax.text(-0.52, layer, "x" if layer % 2 == 0 else "y", ha="right", va="center", fontsize=6, color="gray")


def outcome_map(kinematic: list[dict[str, Any]], physical: dict[str, dict[str, dict[str, Any]]], path: Path,
                title: str) -> str:
    """One tower map per friction scenario (and one kinematic-only map when no physical run exists)."""
    kin = {(r["block"], r["side"]): r for r in kinematic}
    scenarios = list(physical) or ["kinematic only"]
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.6 * len(scenarios) + 2, 11), squeeze=False)
    for ax, name in zip(axes[0], scenarios):
        phys = physical.get(name, {})
        categories = {k: outcome(r, phys.get(f"{k[0]}:{k[1]}")) for k, r in kin.items()}

        def color(row, categories=categories):
            category = categories[(row["block"], row["side"])]
            return OUTCOMES[category][0] if category in OUTCOMES else "#90caf9"

        _cells(ax, kin, 18, color, lambda r: r["side"])
        counts = {c: sum(v == c for v in categories.values()) for c in OUTCOMES}
        done = counts["success"]
        blocks = len({k[0] for k, v in categories.items() if v == "success"})
        ax.set_title(f"{name}\n{done}/108 pushes succeed, {blocks}/54 blocks" if physical else f"{name}", fontsize=10)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c, _ in OUTCOMES.values()]
    fig.legend(handles, [t for _, t in OUTCOMES.values()], loc="lower center", ncol=2, fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    return save(fig, path)


def manipulability_map(kinematic: list[dict[str, Any]], path: Path) -> str:
    """Yoshikawa manipulability and push-force margin for every feasible push."""
    kin = {(r["block"], r["side"]): r for r in kinematic}
    feasible = [r for r in kinematic if r.get("feasible")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 11))
    specs = [("yoshikawa_min", "Worst manipulability along the stroke  w = prod(sigma_i)", "viridis", None),
             ("max_push_force_N", "Largest push force along the stroke before a joint torque limit [N]", "magma", None)]
    for ax, (field, title, cmap, _) in zip(axes, specs):
        values = np.array([r[field] for r in feasible])
        low, high = float(values.min()), float(values.max())
        norm = lambda v, low=low, high=high: (v - low) / (high - low + 1e-12)  # noqa: E731
        colormap = plt.get_cmap(cmap)

        def color(row, field=field, norm=norm, colormap=colormap):
            return colormap(norm(row[field])) if row.get("feasible") else "#eeeeee"

        _cells(ax, kin, 18, color, lambda r, field=field: (f"{r[field]:.3f}" if field == "yoshikawa_min" else f"{r[field]:.0f}") if r.get("feasible") else "")
        ax.set_title(title, fontsize=9)
        mappable = plt.cm.ScalarMappable(cmap=colormap, norm=plt.Normalize(low, high))
        fig.colorbar(mappable, ax=ax, fraction=0.04, pad=0.02)
    fig.suptitle("Manipulability of the feasible pushes (grey: not feasible; left/right half = negative/positive end)", fontsize=11)
    fig.tight_layout()
    return save(fig, path)


def layout_figure(scene, placement: tuple[float, float, float], kinematic: list[dict[str, Any]], path: Path) -> str:
    """Top view: robot base, reach circle, the rotated tower and how many pushes work from each face."""
    from matplotlib.patches import Circle, Polygon
    distance, lateral, yaw_deg = placement
    yaw = math.radians(yaw_deg)
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    center = np.array([distance, lateral])  # tower centre in the robot base frame
    half = scene.block_dimensions[0] / 2
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.add_patch(Circle((0, 0), 0.855, fill=False, ls="--", color="gray"))
    ax.add_patch(Circle((0, 0), 0.075, color="#333"))
    ax.annotate("", xy=(0.3, 0), xytext=(0.0, 0), arrowprops=dict(arrowstyle="->", color="#333", lw=2))
    ax.text(0.31, 0.015, "robot +x", fontsize=8)
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half @ rot.T + center
    ax.add_patch(Polygon(corners, closed=True, color="#d9a864", zorder=2))
    faces = {"-x": (-1, 0), "+x": (1, 0), "-y": (0, -1), "+y": (0, 1)}
    for face, (ux, uy) in faces.items():
        axis = "x" if "x" in face else "y"
        layers = [r for r in kinematic if r["side"] == face]
        ok = sum(bool(r["feasible"]) for r in layers)
        normal = rot @ np.array([ux, uy])
        # The push comes from outside the face and moves the block through the tower.
        start = center + normal * (half + 0.20)
        end = center + normal * (half + 0.01)
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=GREEN if ok else RED, lw=2.5), zorder=3)
        ax.text(*(center + normal * (half + 0.26)), f"push from {face} end\n{ok} of {len(layers)} blocks", ha="center", va="center", fontsize=8,
                color="black", bbox=dict(boxstyle="round", fc="white", ec=GREEN if ok else RED))
    ax.set_aspect("equal")
    ax.set_xlim(-0.2, 1.15)
    ax.set_ylim(-0.75, 0.75)
    ax.set_xlabel("robot base x [m]")
    ax.set_ylabel("robot base y [m]")
    ax.set_title(f"Recommended layout: tower centre {distance:.2f} m ahead, {lateral:+.2f} m lateral, yaw {yaw_deg:g} deg\n"
                 "(dashed: 855 mm FR3 reach; arrows: end faces the arm can push from)", fontsize=9)
    ax.grid(alpha=0.2)
    return save(fig, path)


def distribution_figure(kinematic: list[dict[str, Any]], path: Path) -> str:
    feasible = [r for r in kinematic if r.get("feasible")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    layers = [r["layer"] for r in feasible]
    axes[0].scatter([r["layer"] for r in feasible], [r["yoshikawa_min"] for r in feasible], c=[r["slot"] for r in feasible], cmap="coolwarm")
    axes[0].set_xlabel("layer"), axes[0].set_ylabel("worst manipulability w"), axes[0].set_title("Manipulability by layer")
    axes[1].scatter(layers, [r["force_margin"] for r in feasible], c="tab:purple")
    axes[1].set_yscale("log"), axes[1].axhline(1, color="red", ls="--")
    axes[1].set_xlabel("layer"), axes[1].set_ylabel("max push force / friction force needed"), axes[1].set_title("Force margin (arm torque limit vs friction estimate)")
    axes[2].hist([r["joint_margin_min_rad"] for r in feasible], bins=15, color="tab:green")
    axes[2].set_xlabel("closest approach to a joint limit [rad]"), axes[2].set_title("Joint-limit margin along strokes")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return save(fig, path)


def write_csv(path: Path, kinematic: list[dict[str, Any]], physical: dict[str, dict[str, dict[str, Any]]]) -> None:
    scenarios = list(physical)
    fields = ["block", "layer", "slot", "side", "kinematic", "reason", "yoshikawa_min", "sigma_min", "velocity_gain_min",
              "max_push_force_N", "required_force_N", "force_margin", "joint_margin_min_rad"]
    for name in scenarios:
        fields += [f"{name}: outcome", f"{name}: termination", f"{name}: peak_force_N", f"{name}: neighbour_disp_mm"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in kinematic:
            row = {k: r.get(k) for k in fields if k in r}
            row["kinematic"] = kinematic_outcome(r)
            for name in scenarios:
                p = physical[name].get(f"{r['block']}:{r['side']}")
                row[f"{name}: outcome"] = outcome(r, p)
                if p:
                    row[f"{name}: termination"] = p.get("termination_reason")
                    row[f"{name}: peak_force_N"] = round(p.get("peak_contact_force_N") or 0, 2)
                    row[f"{name}: neighbour_disp_mm"] = round(1000 * (p.get("peak_neighbor_displacement_m") or 0), 1)
            writer.writerow(row)


def success_table(kinematic: list[dict[str, Any]], physical: dict[str, dict[str, dict[str, Any]]]) -> str:
    """HTML table: per block, which end faces were pushed out, per friction scenario."""
    names = list(physical)
    rows = ["<table><tr><th>block</th><th>layer</th>" + "".join(f"<th>{html.escape(n)}</th>" for n in names)
            + "<th>reachable ends (kinematic)</th></tr>"]
    kin: dict[str, list[dict[str, Any]]] = {}
    for r in kinematic:
        kin.setdefault(r["block"], []).append(r)
    for block in sorted(kin):
        cells = []
        for name in names:
            sides = [r["side"] for r in kin[block] if outcome(r, physical[name].get(f"{r['block']}:{r['side']}")) == "success"]
            cells.append("<td class='ok'>" + " ".join(sides) + "</td>" if sides else "<td class='no'>-</td>")
        reach = [r["side"] for r in kin[block] if r.get("feasible")]
        rows.append(f"<tr><td>{block}</td><td>{kin[block][0]['layer']}</td>{''.join(cells)}<td>{' '.join(reach) or '-'}</td></tr>")
    return "\n".join(rows) + "</table>"


def html_report(path: Path, title: str, sections: list[tuple[str, str, str | None]]) -> None:
    """``sections`` are (heading, html body, base64 PNG or None)."""
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>"
             "body{font-family:system-ui,sans-serif;max-width:1250px;margin:2em auto;padding:0 1em;color:#222}"
             "img{max-width:100%;border:1px solid #ddd;margin:.5em 0}table{border-collapse:collapse;font-size:13px}"
             "td,th{border:1px solid #ccc;padding:2px 8px;text-align:left}.ok{background:#c8e6c9}.no{background:#eee}"
             "h2{margin-top:2em;border-bottom:2px solid #ddd}code{background:#f3f3f3;padding:0 3px}"
             f"</style></head><body><h1>{html.escape(title)}</h1>"]
    for heading, body, image in sections:
        parts.append(f"<h2>{html.escape(heading)}</h2>{body}")
        if image:
            parts.append(f"<img src='data:image/png;base64,{image}'>")
    parts.append("</body></html>")
    path.write_text("\n".join(parts))
