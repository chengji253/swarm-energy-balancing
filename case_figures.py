"""Two README figures from the complete Q scan and its synthetic input map."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from scenarios import CELL, DATA

INK, MUTED, BG, GRID = "#112e47", "#496479", "#f5f9fc", "#d1dfe9"
TEAL, BLUE, ORANGE = "#007867", "#395fa3", "#c05f24"


def distribution(rows, path, zh):
    ratios = np.array([float(r["chosen_t"]) / float(r["best_t"]) for r in rows])
    if len(rows) != 960 or not np.all((ratios > 0) & (ratios <= 1 + 1e-10)):
        raise ValueError("Expected 960 valid within-scenario lifetime ratios")
    # Each dot represents exactly one case. Read by row, starting at top left.
    bands = np.digitize(np.sort(ratios)[::-1], [0.95, 0.98, 0.99])
    palette = np.array([ORANGE, BLUE, "#57b6ae", TEAL])
    fig = Figure(figsize=(11.6, 4.0), facecolor=BG)
    fig.text(
        0.042,
        0.86,
        "选定 Q 后，续航离搜索最佳值有多近？"
        if zh
        else "How close does Trade-off Q get to the best lifetime?",
        weight="bold",
        size=18,
    )
    fig.text(
        0.043,
        0.76,
        "每个点代表一个场景，按续航比从高到低排列。"
        if zh
        else "One dot per scenario, sorted by lifetime as a share of the longest mission in that scan.",
        size=11.5,
        color=MUTED,
    )
    ax = fig.add_axes([0.04, 0.077, 0.546, 0.622])
    ax.set_axis_off()
    x = np.arange(960)
    ax.scatter(x % 48, 19 - x // 48, c=palette[bands], s=49, edgecolors="none")
    ax.set(xlim=(-0.7, 47.7), ylim=(-0.7, 19.7), aspect="equal")
    fig.text(0.637, 0.60, "续航比" if zh else "Lifetime ratio", color=MUTED, size=11)
    fig.text(0.95, 0.60, "场景数" if zh else "Cases", color=MUTED, size=11, ha="right")
    for i, txt in enumerate(["≥ 99%", "98% – <99%", "95% – <98%", "< 95%"]):
        y = 0.50 - i * 0.119
        fig.text(
            0.635,
            y,
            "●",
            size=14,
            va="center",
            color=palette[3 - i],
            family="DejaVu Sans",
        )
        fig.text(0.663, y, txt, size=12, va="center", family="DejaVu Sans")
        count = int((bands == 3 - i).sum())
        fig.text(0.865, y, str(count), weight="bold", size=14, va="center", ha="right")
        fig.text(
            0.95,
            y,
            f"{count / len(rows):.1%}",
            size=11.5,
            va="center",
            ha="right",
            color=MUTED,
        )
    fig.savefig(path, dpi=160)


def position_map(ax):
    """Draw the stored sites to scale, with each symbol inside its free grid cell."""
    with np.load(DATA) as data:
        idx, power, _ = data["number_20_1"]
        xy = data["sites_m"][idx.astype(int)]
        free = data["free"]
    cells = np.rint(xy / CELL).astype(int)
    if (
        len(np.unique(cells, axis=0)) != 20
        or not np.array_equal(xy, cells * CELL)
        or np.any(cells < 0)
        or np.any(cells >= free.shape)
        or not free[tuple(cells.T)].all()
    ):
        raise ValueError("Expected 20 distinct positions on free grid cells")

    # The simulation indexes free[x, y]. Image rows run along y.
    width, height = (np.array(free.shape) - 1) * CELL
    half = CELL / 2
    ax.imshow(
        np.where(free.T[:, :, None], [1, 1, 1], [0.73, 0.80, 0.86]),
        extent=(-half, width + half, -half, height + half),
        origin="lower",
        interpolation="nearest",
        aspect="equal",
    )
    peak = power.argmax()
    for i, point in enumerate(xy):
        # Circle radii follow map units, unlike scatter sizes in typographic points.
        radius = CELL * (0.44 if i == peak else 0.30)
        ax.add_patch(Circle(point, radius, color=ORANGE if i == peak else TEAL, lw=0))
    x, y = xy[peak]
    ax.annotate(
        f"{power.max():.0f} W",
        xy=(x, y),
        xytext=(x - 12, y),
        weight="bold",
        color=ORANGE,
        ha="right",
        va="center",
        size=11,
        arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 1.2, "shrinkB": 5},
    )
    ax.plot([3, 3, 23, 23], [95, 93.5, 93.5, 95], color=MUTED, lw=1.3)
    ax.text(13, 95.5, "20 m", color=MUTED, size=9, ha="center", va="bottom")
    ax.set(xlim=(-3, width + 3), ylim=(-3, height + 3), xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_color(GRID)


def example(rows, path, zh):
    row = next(
        r
        for r in rows
        if (r["axis"], r["level"], r["trial"], r["mode"])
        == ("number", "20", "1", "diff")
    )
    fig = Figure(figsize=(11.6, 6.0), facecolor=BG)
    fig.text(
        0.04,
        0.9,
        "20 架无人机的位置" if zh else "20 positions on the map",
        size=16,
        weight="bold",
    )
    fig.text(
        0.46,
        0.9,
        "同一场景下，不同分段数的续航" if zh else "Mission lifetime by segment count",
        size=16,
        weight="bold",
    )
    fig.text(
        0.04,
        0.835,
        "100 m × 100 m   /   8 个障碍物" if zh else "100 m × 100 m   /   8 obstacles",
        color=MUTED,
        size=11,
    )
    fig.text(
        0.46,
        0.835,
        "初始电量不同   /   第 1 组   /   HMK-HMA"
        if zh
        else "Unequal batteries   /   Trial 1   /   HMK-HMA",
        color=MUTED,
        size=11,
    )
    position_map(fig.add_axes([0.04, 0.07, 0.375, 0.725], facecolor="white"))
    ax = fig.add_axes([0.52, 0.175, 0.44, 0.568], facecolor=BG)
    times = np.array([float(row[f"t_{q}"] or "nan") for q in range(1, 51)])
    qs = np.arange(1, 51)
    ax.plot(qs, times, color=BLUE, lw=2.1, marker="o", ms=3.6)
    ax.fill_between(qs, times, 1000, alpha=0.07, color=BLUE)
    ax.set(
        xlim=(0, 51),
        ylim=(990, 1370),
        xticks=[1, 5, 10, 20, 30, 40, 50],
        yticks=[1000, 1100, 1200, 1300],
    )
    ax.set_yticklabels([f"{t} s" for t in (1000, 1100, 1200, 1300)])
    ax.set_xlabel("分段数 Q" if zh else "Segments Q", labelpad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.tick_params(length=0, pad=7, labelsize=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for k, color, label, tx, ty in [
        ("chosen_q", TEAL, "公式" if zh else "Trade-off", 10, 1050),
        ("best_q", ORANGE, "搜索最佳" if zh else "Scan best", 30, 1349),
    ]:
        q = int(row[k])
        t = times[q - 1]
        ax.scatter(q, t, s=95, c=color, edgecolors="white", linewidths=1.4, zorder=5)
        ax.annotate(
            f"{label}  Q = {q}\n{t:,.1f} s",
            xy=(q, t),
            xytext=(tx, ty),
            ha="left",
            va="center",
            size=11,
            weight="bold",
            color=color,
            arrowprops={
                "arrowstyle": "-",
                "connectionstyle": "angle3,angleA=0,angleB=90",
                "color": color,
                "lw": 1.4,
            },
        )
    fig.savefig(path, dpi=160)


def build(folder):
    with (folder / "q_sweep.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    chinese = next(
        (
            f
            for f in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei")
            if f in fonts
        ),
        None,
    )
    for zh, family in [(False, "DejaVu Sans"), (True, chinese)]:
        if family is None:
            print("Install Noto Sans CJK SC to regenerate Chinese figures.")
            continue
        ext = ".zh-CN.png" if zh else ".png"
        with rc_context(
            {
                "font.family": [family, "DejaVu Sans"],
                "font.size": 11,
                "text.color": INK,
                "axes.labelcolor": MUTED,
                "xtick.color": MUTED,
                "ytick.color": MUTED,
            }
        ):
            distribution(rows, folder / ("retention" + ext), zh)
            example(rows, folder / ("scenario" + ext), zh)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    build(parser.parse_args().directory)
