"""Build the README figures and summary from the demo and paired simulation rows."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

from cancellation import build as cancellation_figure
from case_figures import build as case_figures
from demo import experiment
from handoffs import build as handoff_animation
from heuristic import schedule
from model import costs
from tradeoff import build as tradeoff_figure
from why_q import build as why_q_figure

ROOT = Path(__file__).resolve().parent
INK, MUTED, BG, GRID = "#132e46", "#50677c", "#f6f9fb", "#d8e2e9"
GREEN, BLUE, ORANGE = "#00796b", "#3657a7", "#b65218"
mpl.rcParams.update(
    {
        "text.color": INK,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def demo_figure(folder):
    s = experiment()
    _g, p, h, result = schedule(s)
    dt, _ = costs(s, p)
    fig = Figure(figsize=(11.4, 4.05), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 114), ylim=(0, 40.5))
    ax.axis("off")
    ax.text(
        4,
        35.2,
        "Three drones share the most demanding position",
        weight="bold",
        size=18,
    )
    ax.text(
        4,
        31.7,
        f"Each starts with {s.e[0] / 1000:g} kJ. The mission ends when the first battery runs out.",
        color=MUTED,
        size=11.3,
    )
    ax.plot([83, 83], [4, 28], color=GRID, lw=1)
    colors = [GREEN, BLUE, ORANGE]
    y = [20, 13, 6]
    starts = np.cumsum(dt + h) - h
    for slot, power in enumerate(s.c):
        ax.text(4, y[slot] + 0.7, f"P{slot + 1}", size=12, weight="bold", va="center")
        ax.text(4, y[slot] - 1.35, f"{power:.0f} W", size=10, color=MUTED, va="center")
    x0, width = 13, 16
    for j, row in enumerate(p):
        x = x0 + j * 25
        ax.text(
            x + width / 2,
            25.5,
            f"{starts[j]:.1f} – {starts[j] + h[j]:.1f} s",
            size=10,
            ha="center",
            color=MUTED,
        )
        if j > 0:
            ax.text(x - 4.5, 25.5, f"{dt[j]:g} s", size=9, weight="bold", ha="center")
        for drone, pos in enumerate(row):
            c = colors[drone]
            if j > 0:
                ax.plot([x - 9, x], [y[p[j - 1, drone]], y[pos]], color=BG, lw=6)
                ax.plot([x - 9, x], [y[p[j - 1, drone]], y[pos]], color=c, lw=2.7)
            ax.add_patch(
                FancyBboxPatch(
                    (x, y[pos] - 2.35),
                    width,
                    4.7,
                    boxstyle="round,pad=0,rounding_size=.65",
                    fc=c,
                    lw=0,
                    zorder=4,
                )
            )
            ax.text(
                x + width / 2,
                y[pos],
                "Drone " + chr(65 + drone),
                weight="bold",
                size=11.5,
                color="white",
                ha="center",
                va="center",
                zorder=5,
            )
    for yi, label, val, c in [
        (25, "Total hover time", h.sum(), INK),
        (17, "Total transfer time", dt.sum(), INK),
        (9, "Mission time", result.lifetime, GREEN),
    ]:
        ax.text(87, yi, label, color=MUTED, size=11)
        ax.text(87, yi - 3.7, f"{val:.2f} s", size=18, weight="bold", color=c)
    fig.savefig(folder / "rotation.png", dpi=170)


def write_q_summary(folder):
    with (folder / "q_sweep.csv").open(encoding="utf8", newline="") as f:
        scans = list(csv.DictReader(f))
    if len(scans) != 960:
        raise ValueError("Use a complete Q scan with 960 scenarios.")
    fraction = [float(r["chosen_t"]) / float(r["best_t"]) for r in scans]
    summary = {
        "cases": len(scans),
        "mean_selected_over_best_scanned_pct": 100 * mean(fraction),
        "worst_selected_loss_pct": 100 * (1 - min(fraction)),
        "exact_integer_matches": sum(r["chosen_q"] == r["best_q"] for r in scans),
    }
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "results")
    folder = parser.parse_args().directory
    demo_figure(folder)
    write_q_summary(folder)
    tradeoff_figure(folder)
    cancellation_figure(folder)
    handoff_animation(folder)
    case_figures(folder)
    why_q_figure(folder)
