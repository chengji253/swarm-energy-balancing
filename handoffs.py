"""Render a schematic of the actual three-drone demo for the README."""

from functools import lru_cache
from math import cos, pi, sin
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from demo import experiment
from heuristic import schedule
from model import costs

# Use screen coordinates for the diagram. No flight paths are planned here.
W, H = 1200, 368
S = 2
NAVY = "#0b1f36"
WHITE = "#f2f9ff"
MINT = "#4be6c0"
COLORS = [MINT, "#72baff", "#ffac65"]
SITES = np.array([[829, 84], [644, 224], [1014, 224]])
FONT = font_manager.findfont("DejaVu Sans")
BOLD = font_manager.findfont(
    font_manager.FontProperties(family="DejaVu Sans", weight="bold")
)


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype(BOLD if bold else FONT, size * S)


class Scene:
    def __init__(self, base=None):
        self.img = (
            Image.new("RGB", (W * S, H * S), NAVY) if base is None else base.copy()
        )
        self.d = ImageDraw.Draw(self.img)

    def text(self, x, y, s, size, color=WHITE, bold=False, anchor="lm"):
        self.d.text((x * S, y * S), s, fill=color, font=font(size, bold), anchor=anchor)

    def line(self, points, color, w=1):
        self.d.line(
            [(round(x * S), round(y * S)) for x, y in points],
            color,
            width=round(w * S),
            joint="curve",
        )

    def polygon(self, points, color):
        self.d.polygon([(round(x * S), round(y * S)) for x, y in points], color)

    def oval(self, x, y, rx, ry, color=None, edge=None, w=1):
        self.d.ellipse(
            ((x - rx) * S, (y - ry) * S, (x + rx) * S, (y + ry) * S),
            fill=color,
            outline=edge,
            width=round(S * w),
        )

    def drone(self, x, y, i, phase):
        color = COLORS[i]
        for sign in (-1, 1):
            self.line(
                [
                    (x + sign * 24, y + 9),
                    (x + sign * 31, y + 27),
                    (x + sign * 18, y + 30),
                ],
                "#86a3b9",
                4,
            )
            self.line([(x - 53, y + sign * 23), (x + 53, y - sign * 23)], "#061525", 15)
            self.line(
                [(x - 53, y + sign * 23 - 4), (x + 53, y - sign * 23 - 4)],
                "#809cae",
                10,
            )
            self.line(
                [(x - 53, y + sign * 23 - 7), (x + 53, y - sign * 23 - 7)], "#e6f4fe", 4
            )
        for u in (-1, 1):
            for v in (-1, 1):
                a, b = x + u * 53, y + v * 23 - 12
                self.oval(a, b + 7, 9, 7, color)
                self.oval(a, b + 4, 10, 7, "#30475e")
                self.oval(a, b, 32, 13, "#1a3850", "#84a6bf", 1.5)
                self.oval(a, b, 28, 11, None, "#385b73")
                angle = phase * u * v + u + 2 * v
                for t in (angle, angle + pi):
                    self.polygon(
                        [
                            (a + cos(t + k) * r, b + sin(t + k) * r * 0.4)
                            for k, r in [
                                (0, 1),
                                (0.45, 15),
                                (0.1, 29),
                                (-0.16, 27),
                                (-0.38, 9),
                            ]
                        ],
                        "#7496af",
                    )
                self.oval(a, b, 7, 4, "#d9ebf9")
                self.oval(a, b, 4, 2.6, color)
        outline = [
            (-28, -10),
            (-15, -22),
            (15, -22),
            (28, -10),
            (22, 11),
            (12, 18),
            (-12, 18),
            (-22, 11),
        ]
        for h, c in [(9, "#051527"), (5, "#9cb8cb"), (1, WHITE), (-3, color)]:
            self.polygon([(x + dx, y + dy + h) for dx, dy in outline], c)
        self.text(x, y - 5, chr(i + 65), 24, NAVY, True, "mm")
        self.oval(x, y + 21, 7, 5, NAVY)
        self.oval(x, y + 21, 3, 3, "#85adb9")


def backdrop(s):
    a = Scene()
    # A clipped isometric grid and landing rings indicate positions, not paths.
    for i in range(-12, 14):
        for side in (-1, 1):
            a.line([(470, i * 44 + side * 182), (1200, i * 44 - side * 182)], "#132f47")
    for x, y in [(555, 59), (1138, 65), (825, 296), (1117, 175), (524, 181), (954, 38)]:
        a.line([(x - 4, y), (x + 4, y)], "#3d607b", 1.5)
        a.line([(x, y - 4), (x, y + 4)], "#3d607b", 1.5)
    a.line([(x, y + 53) for x, y in SITES[[0, 1, 2, 0]]], "#39657b", 2)
    for j, (x, y) in enumerate(SITES):
        c = "#ffd696" if j == 0 else "#aac8db"
        a.oval(x, y + 53, 89, 26, NAVY, "#315066", 1.5)
        a.oval(x, y + 53, 75, 20, "#183b50", c, 2)
        a.oval(x, y + 53, 47, 11, "#10263b")
        a.text(
            x,
            y + (53 if j == 0 else 101),
            f"P{j + 1}  ·  {s.c[j]:.0f} W",
            19 if j == 0 else 21,
            c,
            True,
            "mm",
        )
    a.text(51, 56, "HMK-HMA    /    Q = 3", 18, MINT, True)
    a.text(48, 119, "Trade-off Q", 57, WHITE, True)
    a.text(51, 181, f"P1   /   {s.c[0]:g} W", 23, "#ffd696", True)
    a.line([(50, 212), (406, 212)], "#2b4a63", 2)
    return a.img


def render(base, plan, starts, j, t):
    a = Scene(base)
    for k, row in enumerate(plan):
        x = 96 + k * 129
        i = int(np.argmin(row))
        if k:
            a.line([(x - 91, 271), (x - 42, 271)], "#688ba4", 2)
            a.line([(x - 50, 265), (x - 42, 271), (x - 50, 277)], "#688ba4", 2)
        active = j == k and not t
        a.oval(x, 271, 30, 30, COLORS[i] if active else NAVY, COLORS[i], 2.5)
        a.text(x, 271, chr(65 + i), 27, NAVY if active else COLORS[i], True, "mm")
        a.text(
            x,
            327,
            f"{starts[k]:.1f} s",
            17,
            WHITE if active else "#91b0c9",
            False,
            "mm",
        )
    xy = SITES[plan[j]].astype(float)
    if t:
        start = xy.copy()
        end = SITES[plan[j + 1]]
        # Offset the two swapping symbols on opposite sides of their midpoint.
        xy += (end - start) * (0.5 - 0.5 * cos(pi * t))
        xy += (
            np.column_stack((start[:, 1] - end[:, 1], end[:, 0] - start[:, 0]))
            * 0.38
            * sin(pi * t)
        )
    for i in np.argsort(xy[:, 1]):
        x, y = xy[i]
        a.drone(x, y, i, t * 8 * pi)
    return a.img.resize((W, H), Image.Resampling.LANCZOS)


def build(folder):
    s = experiment()
    g, plan, hover, _ = schedule(s)
    starts = np.cumsum(costs(s, plan)[0] + hover) - hover
    if g.q != 3 or plan.shape != (3, 3) or list(plan[0]) != [0, 1, 2]:
        raise ValueError("Expected the three-segment demo.")
    base = backdrop(s)
    frames = []
    delays = []
    for j in range(3):
        for i in range(16 if j < 2 else 1):
            frame = render(base, plan, starts, j, i / 16)
            frames.append(
                frame.quantize(colors=192, dither=Image.Dither.NONE)
                if not frames
                else frame.quantize(palette=frames[0], dither=Image.Dither.NONE)
            )
            delays.append(1650 if i == 0 else 60)
    frames[0].save(
        folder / "handoffs.gif",
        save_all=True,
        append_images=frames[1:],
        duration=delays,
        loop=0,
        disposal=1,
        optimize=True,
    )


if __name__ == "__main__":
    build(Path(__file__).resolve().parent / "results")
