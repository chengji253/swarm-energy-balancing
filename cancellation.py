"""Show which part of Trade-off Q depends on the unknown first-depleting drone."""

import argparse
import json
from math import isclose, sqrt
from pathlib import Path

import numpy as np

from heuristic import classify, schedule
from model import Scenario
from scenarios import cases

ROOT = Path(__file__).resolve().parent


def four_drones():
    return Scenario(
        e=[900000, 800000, 700000, 600000],
        c=[600, 600, 420, 380],
        travel=10 * (1 - np.eye(4)),
        nominal=1500,
        mu=1.5,
    )


def coefficients(s, group, z):
    """Vary only the proxy z. Keep all physical inputs and group membership fixed."""
    if group.fixed or group.max_cost <= 0 or z <= 0:
        raise ValueError(
            "This illustration requires one rotating group and positive costs."
        )
    K = float(s.c.max() * s.e.sum() / s.c.sum())
    A = group.max_cost
    a, b = A / float(z), K / float(z)
    ratio = b / a
    if not isclose(ratio, K / A, rel_tol=1e-12):
        raise ArithmeticError("Common factor did not cancel")
    root = ratio / (sqrt(b * b + ratio) + b)
    return {
        "z_kJ": float(z) / 1000,
        "a": a,
        "b": b,
        "ratio": ratio,
        "root": root,
        "q": max(1, round(root)),
    }


def example():
    s = four_drones()
    group, _, _, result = schedule(s)
    z = s.e[np.argmin(result.remaining)]
    rows = [coefficients(s, group, x) for x in sorted([*s.e, s.e.mean()])]
    mean_row = next(row for row in rows if row["z_kJ"] == s.e.mean() / 1000)
    if not isclose(mean_row["root"], group.q_real) or mean_row["q"] != group.q:
        raise ArithmeticError("Example and scheduler disagree")
    return {
        "bottleneck_kJ": float(z) / 1000,
        "mean_kJ": float(s.e.mean()) / 1000,
        "A_kJ": group.max_cost / 1000,
        "K_kJ": float(s.c.max() * s.e.sum() / s.c.sum()) / 1000,
        "rows": rows,
    }


def sensitivity():
    """Check the widest possible proxy range in unequal-energy whole-group cases."""
    spreads = []
    jumps = []
    for (_, _, _, mode), s in cases():
        g = classify(s)
        if mode != "diff" or g.fixed:
            continue
        lo, mid, hi = [
            coefficients(s, g, x) for x in (s.e.min(), s.e.mean(), s.e.max())
        ]
        if not (
            lo["root"] <= mid["root"] <= hi["root"] and isclose(mid["root"], g.q_real)
        ):
            raise ArithmeticError("Unexpected ordering or mismatch with the scheduler")
        spreads.append(hi["root"] - lo["root"])
        jumps.append(hi["q"] - lo["q"])
    return {
        "cases": len(spreads),
        "mean_root_span": float(np.mean(spreads)),
        "max_root_span": max(spreads),
        "identical_integer": jumps.count(0),
        "max_integer_span": max(jumps),
    }


def draw(data, folder):
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyBboxPatch

    ink, sub, teal, gold, bg = "#132e46", "#48657a", "#006d62", "#b04b16", "#f6f9fb"
    fig = Figure(figsize=(11.6, 4.25), facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 116), ylim=(0, 42.5))
    ax.axis("off")

    def text(x, y, t, size=11, c=ink, align="left", bold=False):
        ax.text(
            x,
            y,
            t,
            ha=align,
            va="center",
            fontsize=size,
            color=c,
            weight="bold" if bold else "normal",
        )

    text(3.6, 37.9, "One unknown appears in both denominators", 17.5, bold=True)
    text(
        3.6,
        33.8,
        "Four drones   /   Fixed total energy, position powers and travel times",
        11,
        sub,
    )
    ax.plot([56.6, 56.6], [4.5, 30], color="#d4e1e9")
    text(3.6, 27.2, "CANCELLATION", 10, teal, bold=True)
    text(60.3, 27.2, "CHANGE ONLY THE BATTERY ESTIMATE", 10, teal, bold=True)
    text(6.9, 17.3, r"$\frac{b}{a}$", 27, align="center")
    text(12.4, 17.3, "=", 21, align="center")
    for x, top, bottom in [(18.5, "K", "z"), (30, "z", "A")]:
        for y, t in [(20, top), (14.6, bottom)]:
            text(x, y, "$" + t + "$", 21, gold if t == "z" else ink, "center")
            if t == "z":
                ax.plot([x - 1.6, x + 1.6], [y - 1.15, y + 1.15], color=gold, lw=1.4)
        ax.plot([x - 2, x + 2], [17.3, 17.3], color=ink, lw=1.4)
    text(24.25, 17.3, r"$\times$", 20, align="center")
    text(35.5, 17.3, "=", 21, align="center")
    text(41.4, 17.3, r"$\frac{K}{A}$", 26, teal, "center")
    text(48.95, 17.3, f"= {data['rows'][0]['ratio']:g}", 18, teal, "center", True)
    text(
        3.6,
        6.6,
        r"$z$ = estimated initial energy of the first drone to run out",
        10.1,
        sub,
    )
    cols = [65.3, 79.5, 93, 106.8]
    for x, t in zip(cols, [r"$z$ (kJ)", r"$b/a$", r"$Q_0$", "Rounded Q"], strict=True):
        text(x, 22.4, t, 11, sub, "center", True)
    for y, r in zip([18.3, 15, 11.7, 8.4, 5.1], data["rows"], strict=True):
        marked = r["z_kJ"] == data["mean_kJ"]
        if marked:
            ax.add_patch(
                FancyBboxPatch(
                    (60, y - 1.55),
                    52.5,
                    3.1,
                    boxstyle="round,pad=0,rounding_size=.38",
                    lw=0,
                    fc="#dcefe9",
                )
            )
        for j, (x, t) in enumerate(
            zip(
                cols,
                [
                    f"{r['z_kJ']:.0f}",
                    f"{r['ratio']:.0f}",
                    f"{r['root']:.3f}",
                    str(r["q"]),
                ],
                strict=True,
            )
        ):
            text(
                x,
                y,
                t,
                11.3,
                teal if j in (1, 3) or marked else ink,
                "center",
                marked or j == 3,
            )
    fig.savefig(folder / "cancellation.png", dpi=160)


def build(folder):
    data = example()
    stats = sensitivity()
    summary = {"example": data, "unequal_whole_group": stats}
    (folder / "cancellation.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )
    draw(data, folder)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "results")
    print(json.dumps(build(parser.parse_args().directory), indent=2))
