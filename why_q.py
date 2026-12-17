"""Reproduce the four-panel Trade-off Q figure using only synthetic scenarios."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from heuristic import classify, hmk
from model import costs
from scenarios import cases

FACTORS = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
BASE = 2
LIMIT = 50


def scan(s):
    """Travel scales linearly. Reuse each assignment across all five time scales."""
    group = classify(s)
    chosen = np.array([classify(replace(s, travel=s.travel * f)).q for f in FACTORS])
    times = np.full((len(FACTORS), LIMIT), np.nan)
    energy = np.zeros((LIMIT, 2))
    for j in range(LIMIT):
        plan = hmk(s, j + 1, group)
        dt, de = costs(s, plan)
        load = s.c[plan].sum(axis=0)
        charge = s.e - FACTORS[:, None] * de.sum(axis=0)
        hover = (charge / load).min(axis=1)
        feasible = hover >= 0
        times[feasible, j] = (j + 1) * hover[feasible] + FACTORS[feasible] * dt.sum()
        energy[j] = (
            (charge[BASE] - hover[BASE] * load).sum(),
            de.sum() - s.c.sum() * dt.sum(),
        )
    best = np.nanmax(times, axis=1)
    if not np.isfinite(best).all():
        raise ValueError("A travel scale has no feasible schedule")
    best_q = np.argmax(np.abs(times - best[:, None]) < 1e-7, axis=1) + 1
    q = group.q
    selected = np.array([1, 4, q, 2 * q, best_q[BASE]]) - 1
    if selected.max() >= LIMIT or not np.isfinite(times[BASE, selected]).all():
        raise ValueError("Missing feasible schedule for panel A")
    return (
        times[BASE],
        energy[selected] * 100 / s.e.sum(),
        np.column_stack((chosen, best_q)),
    )


def collect(folder):
    with (folder / "q_sweep.csv").open(encoding="utf8", newline="") as f:
        rows = {
            (r["axis"], int(r["level"]), int(r["trial"]), r["mode"]): r
            for r in csv.DictReader(f)
        }
    if len(rows) != 960:
        raise ValueError("Expected the complete 960-scenario scan")
    charges, counts, near = [], [], []
    lifetime = {"same": [], "diff": []}
    for key, s in cases():
        row = rows.pop(key)
        t, energy, q = scan(s)
        ref = [float(row[f"t_{i}"] or "nan") for i in range(1, LIMIT + 1)]
        np.testing.assert_allclose(t, ref, rtol=0, atol=1e-7, equal_nan=True)
        if tuple(q[BASE]) != (int(row["chosen_q"]), int(row["best_q"])):
            raise ValueError(f"Baseline Q mismatch for {key}")
        ratio = t / np.nanmax(t)
        charges.append(energy)
        counts.append(q)
        near.append(np.count_nonzero(ratio >= 0.99 - 1e-11))
        lifetime[key[-1]].append(100 * ratio[1:12])
    return (
        np.mean(charges, axis=0),
        np.mean(counts, axis=0),
        near,
        {k: np.mean(v, axis=0) for k, v in lifetime.items()},
    )


def draw(folder, data, chinese_font=None):
    parts, scales, near, lifetime = data
    family = chinese_font or "DejaVu Sans"

    def label(en, zh):
        return zh if chinese_font else en

    ink, teal, blue, gold, grey, grid = (
        "#172E45",
        "#00796F",
        "#3D66A4",
        "#C56532",
        "#475F75",
        "#DFE7EB",
    )
    with rc_context(
        {
            "font.family": [family, "DejaVu Sans"],
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": grey,
            "ytick.color": grey,
            "svg.hashsalt": "Q-explanation",
        }
    ):
        fig = Figure(figsize=(12.6, 7.9))
        fig.text(
            0.053,
            0.93,
            label("Why does Trade-off Q work?", "Trade-off Q 为什么有效？"),
            fontsize=20,
            weight="bold",
        )
        fig.text(
            0.053,
            0.883,
            label(
                "960 scenarios   /   HMK-HMA tests Q = 1–50 in each scenario and discards infeasible schedules.",
                "960 组同场景对照   /   每个场景按 HMK_HMA 搜索 1 至 50 段，剔除不可行方案",
            ),
            fontsize=11,
            color=grey,
        )

        def panel(rect, title):
            ax = fig.add_axes(rect)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=grid, linewidth=0.7)
            ax.set_title(
                title,
                loc="left",
                pad=11,
                fontsize=label(11.3, 12.5),
                weight="bold",
                color=ink,
            )
            ax.tick_params(length=0, pad=6)
            return ax

        a = panel(
            [0.075, 0.53, 0.388, 0.26],
            label(
                "A   More segments leave less charge but cost more energy",
                "A   分段更多，剩余电量更少，但换位更耗电",
            ),
        )
        x = np.arange(len(parts))
        h = parts[:, 0]
        j = parts[:, 1]
        a.bar(x, h, color=blue, width=0.56, label=label("Unused charge", "未用电量"))
        a.bar(
            x,
            j,
            color=gold,
            width=0.56,
            bottom=h,
            label=label("Extra travel energy", "换位额外消耗"),
        )
        a.set_ylim(0, 21)
        a.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        a.set_xticks(
            x,
            [
                "Q = 1",
                "Q = 4",
                label("Trade-off Q", "公式 Q"),
                label("Twice Q", "公式 Q × 2"),
                label("Scan best", "搜索最佳"),
            ],
        )
        for xi, hi in enumerate(h + j):
            a.text(xi, hi + 0.5, f"{hi:.2f}%", ha="center", fontsize=9.5)
        a.legend(loc="upper right", frameon=False)
        b = panel(
            [0.565, 0.53, 0.388, 0.26],
            label(
                "B   Longer transfers favor fewer segments",
                "B   换位时间变长，公式和搜索都偏向更少分段",
            ),
        )
        for k, name, color, marker in [
            (0, label("Mean Trade-off Q", "公式 Q 均值"), teal, "o"),
            (1, label("Mean best Q in scan", "搜索最佳 Q 均值"), blue, "s"),
        ]:
            b.plot(
                x,
                scales[:, k],
                color=color,
                marker=marker,
                markersize=6,
                linewidth=2.2,
                label=name,
            )
        b.set_xticks(
            x,
            [
                label("0.25×", "0.25 倍"),
                label("0.5×", "0.5 倍"),
                label("Baseline", "原时间"),
                label("2×", "2 倍"),
                label("4×", "4 倍"),
            ],
        )
        b.set_ylim(0, 16)
        b.set_yticks([0, 4, 8, 12, 16])
        b.legend(frameon=False)
        c = panel(
            [0.075, 0.116, 0.388, 0.26],
            label(
                "C   How many Q values reach 99% of the best lifetime?",
                "C   多个 Q 能达到搜索最佳续航的 99%",
            ),
        )
        bins = [near.count(i) for i in range(1, 6)] + [
            sum(6 <= v <= 10 for v in near),
            sum(v > 10 for v in near),
        ]
        c.bar(range(7), bins, color=[gold] + [teal] * 6, width=0.63)
        c.set_xticks(
            range(7),
            [
                label("1", "1 个"),
                label("2", "2 个"),
                label("3", "3 个"),
                label("4", "4 个"),
                label("5", "5 个"),
                label("6–10", "6–10 个"),
                label(">10", ">10 个"),
            ],
        )
        c.set_ylim(0, max(bins) * 1.23)
        c.set_ylabel(label("Scenarios", "样本数"))
        for i, h in enumerate(bins):
            c.text(i, h + 5, str(h), ha="center")
        d = panel(
            [0.565, 0.116, 0.388, 0.26],
            label(
                "D   With equal starting charge, odd and even Q differ",
                "D   等电量组存在奇偶波动，续航并不平滑",
            ),
        )
        for mode, name, color, marker in [
            ("same", label("Equal charge", "相同初始电量"), teal, "o"),
            ("diff", label("Unequal charge", "不同初始电量"), blue, "s"),
        ]:
            yy = lifetime[mode]
            d.plot(
                range(2, 13), yy, color=color, marker=marker, linewidth=2, label=name
            )
        d.set_xticks(range(2, 13))
        d.set_ylim(94, 100)
        d.set_yticks([94, 96, 98, 100])
        d.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        d.legend(frameon=False, ncol=2, loc="lower right", fontsize=9.2)
        d.set_xlabel(label("Fixed segment count Q", "固定分段数 Q"))
        fig.text(
            0.053,
            0.024,
            label(
                "A   Share of initial energy.     B   Same 960 cases at each travel time scale.     C   Counts include nonconsecutive Q values.     D   Mean lifetime relative to each case’s scan best.",
                "A 的分母为初始总电量。B 每档使用相同的 960 个场景。C 按样本计数，合格的 Q 可以不连续。D 为各样本续航与该样本搜索最佳值之比的均值。",
            ),
            fontsize=9,
            color=grey,
        )
        name = "why_q.zh-CN.png" if chinese_font else "why_q.png"
        fig.savefig(folder / name, dpi=155)


def build(folder):
    data = collect(folder)
    draw(folder, data)
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"):
        if family in fonts:
            draw(folder, data, family)
            break
    else:
        print("Chinese figure skipped. Install Noto Sans CJK SC to render it.")
    print(
        f"{sum(v >= 2 for v in data[2])} scenarios have at least two Q values within 1% of the best lifetime."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    build(parser.parse_args().directory)
