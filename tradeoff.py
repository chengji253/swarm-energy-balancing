"""Reconstruct the two energy costs behind the Trade-off Q example."""

import csv
from pathlib import Path
from statistics import mean

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle

from heuristic import classify, hma, hmk
from model import evaluate
from scenarios import cases

ROOT = Path(__file__).resolve().parent
LABELS = ("One segment", "Trade-off Q", "Twice the chosen Q")


def collect(folder):
    """Compare one segment, the selected count and its double on identical inputs."""
    with (folder / "q_sweep.csv").open(encoding="utf8", newline="") as f:
        scans = {
            (r["axis"], int(r["level"]), int(r["trial"]), r["mode"]): r
            for r in csv.DictReader(f)
        }
    if len(scans) != 960:
        raise ValueError("Use a full 960-case scan")
    stats = {label: [] for label in LABELS}
    for key, s in cases():
        scan = scans.pop(key)
        group = classify(s)
        if group.q != int(scan["chosen_q"]):
            raise ValueError(f"Selected Q mismatch for {key}")
        best = float(scan["best_t"])
        for name, q in zip(LABELS, (1, group.q, 2 * group.q), strict=True):
            plan = hmk(s, q, group)
            hover = hma(s, plan)
            if hover is None or not scan.get(f"t_{q}"):
                raise ValueError(f"Missing or infeasible Q={q} for {key}")
            r = evaluate(s, plan, hover)
            if abs(r.lifetime - float(scan[f"t_{q}"])) > 1e-7:
                raise ValueError(f"Lifetime mismatch at Q={q} for {key}")
            unused = r.remaining.sum() / s.e.sum()
            # Movement contributes to the mission clock. Only energy above the
            # same interval of normal hovering counts as extra travel cost.
            extra = (r.move_energy - s.c.sum() * r.move_time) / s.e.sum()
            if not np.isclose(
                unused + extra + r.lifetime * s.c.sum() / s.e.sum(),
                1,
                rtol=0,
                atol=1e-10,
            ):
                raise ValueError(f"Energy imbalance at Q={q} for {key}")
            stats[name].append((100 * unused, 100 * extra, 100 * r.lifetime / best))
    if scans:
        raise ValueError("Unmatched scenarios")
    return [
        (name, len(values), *(mean(col) for col in zip(*values, strict=True)))
        for name, values in stats.items()
    ]


def build(folder):
    rows = collect(folder)
    with (folder / "tradeoff_q.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            (
                "policy",
                "cases",
                "unused_energy_pct",
                "extra_travel_energy_pct",
                "lifetime_over_scan_best_pct",
            )
        )
        w.writerows(rows)
    ink, grey, teal, blue, rust = "#102D43", "#49647A", "#006A5D", "#3861A2", "#B94F1A"
    fig = Figure(figsize=(11.6, 3.78), facecolor="#F5F9FB")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 116), ylim=(0, 37.8))
    ax.axis("off")

    def label(x, y, value, **kwargs):
        ax.text(x, y, value, va="center", **kwargs)

    label(3.7, 33.2, "Trade-off Q", fontsize=18, weight="bold", color=teal)
    label(
        23,
        33.2,
        "When does another rotation pay off?",
        fontsize=17,
        weight="bold",
        color=ink,
    )
    label(3.7, 27.8, "Segment count", color=grey, fontsize=11)
    for x, color, text in [
        (27, blue, "Unused charge"),
        (50, rust, "Extra travel energy"),
    ]:
        ax.add_patch(Rectangle((x, 27.1), 1.4, 1.4, color=color))
        label(x + 2.2, 27.8, text, color=grey, fontsize=11)
    label(112.1, 27.8, "Lifetime vs. scan best", color=grey, ha="right", fontsize=11)
    ax.plot([3.7, 112.1], [25.4, 25.4], color="#D3DFE6", lw=0.9)
    for i, (key, n, unused, extra, retention) in enumerate(rows):
        y = 21.9 - 6 * i
        active = i == 1
        if active:
            ax.add_patch(
                FancyBboxPatch(
                    (2, y - 2.85),
                    112,
                    5.7,
                    boxstyle="round,pad=0,rounding_size=.7",
                    fc="#DCF1EB",
                    lw=0,
                )
            )
        color = teal if active else ink
        label(
            3.7,
            y,
            key,
            color=color,
            fontsize=11.7,
            weight="bold" if active else "normal",
        )
        x = 27
        for value, bar_color in [(unused, blue), (extra, rust)]:
            width = value * 2.48
            ax.add_patch(Rectangle((x, y - 1.23), width, 2.46, fc=bar_color, ec="none"))
            x += width
        label(x + 1.25, y, f"{unused + extra:.2f}%", color=grey, fontsize=11.1)
        label(
            112.1,
            y,
            f"{retention:.2f}%",
            color=color,
            ha="right",
            fontsize=15,
            weight="bold" if active else "normal",
        )
    ax.plot([3.7, 112.1], [6.7, 6.7], color="#D3DFE6", lw=0.9)
    label(
        3.7,
        3.45,
        f"Bars show shares of initial energy. Lifetime is relative to the best time in each Q = 1–50 scan. Means over {n} cases.",
        color=grey,
        fontsize=10.1,
    )
    fig.savefig(folder / "tradeoff_q.png", dpi=170)


if __name__ == "__main__":
    build(ROOT / "results")
