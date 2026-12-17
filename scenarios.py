"""Self-contained paired Monte Carlo scenarios. Obstacles and sites are saved with the inputs."""

import math
from heapq import heappop, heappush
from pathlib import Path

import numpy as np

from model import Scenario

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "simulation.npz"
SIZES = (3, 5, *range(10, 101, 10))
MINUTES = tuple(range(10, 121, 10))
SEED = 20261215
CELL = 2.0
SPEED = 5.0
# Fixed example city. All limits inclusive, coordinates in grid cells.
BLOCKS = [
    (5, 5, 12, 16),
    (18, 0, 22, 11),
    (29, 8, 40, 14),
    (41, 20, 47, 26),
    (15, 21, 26, 27),
    (3, 31, 9, 44),
    (22, 34, 31, 45),
    (37, 33, 44, 39),
]


def grid_graph(free):
    graph = {}
    for x, y in zip(*np.where(free)):
        x, y = int(x), int(y)
        nbr = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                u, v = x + dx, y + dy
                if (
                    (dx or dy)
                    and 0 <= u < len(free)
                    and 0 <= v < free.shape[1]
                    and free[u, v]
                    and free[x, v]
                    and free[u, y]
                ):
                    nbr.append(((u, v), math.sqrt(2.0) if dx and dy else 1.0))
        graph[x, y] = nbr
    return graph


def astar(graph, start, goal):
    """Eight-neighbor A* with consistent octile distance, no diagonal corner cutting."""
    opened = [(0.0, 0.0, start)]
    best = {start: 0.0}
    done = set()
    while opened:
        _, neg, node = heappop(opened)
        if node in done:
            continue
        if node == goal:
            return -neg
        done.add(node)
        for nxt, step in graph[node]:
            cost = step - neg
            if nxt in done or cost >= best.get(nxt, math.inf) - 1e-12:
                continue
            dx, dy = abs(nxt[0] - goal[0]), abs(nxt[1] - goal[1])
            heuristic = max(dx, dy) + (math.sqrt(2.0) - 1) * min(dx, dy)
            best[nxt] = cost
            heappush(opened, (cost + heuristic, -cost, nxt))
    raise ValueError("disconnected sites")


def generate(path=DATA, seed=SEED):
    free = np.ones((51, 51), dtype=bool)
    for x1, y1, x2, y2 in BLOCKS:
        free[x1 : x2 + 1, y1 : y2 + 1] = False
    rng = np.random.default_rng(seed)
    graph = grid_graph(free)
    sites = rng.choice(np.argwhere(free), size=256, replace=False)
    coords = list(map(tuple, sites.tolist()))
    travel = np.zeros((len(sites), len(sites)))
    for i, a in enumerate(coords):
        for j, b in enumerate(coords[:i]):
            travel[i, j] = travel[j, i] = astar(graph, a, b) * CELL / SPEED
    arrays = {"seed": seed, "sites_m": sites * CELL, "free": free, "travel": travel}
    for axis, levels in [("number", SIZES), ("energy", MINUTES)]:
        for level in levels:
            n, minutes = (level, 20) if axis == "number" else (20, level)
            center = 600 * minutes * 60
            spread = 100000 if axis == "number" else 0.25 * center
            for trial in range(1, 21):
                ids = rng.choice(len(sites), n, replace=False)
                power = np.rint(rng.uniform(400, 800, n))
                energy = np.rint(rng.uniform(center - spread, center + spread, n))
                arrays[f"{axis}_{level}_{trial}"] = np.array([ids, power, energy])
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, **arrays)


def cases(path=DATA):
    with np.load(path) as db:
        mat = db["travel"]
        for axis, levels in [("number", SIZES), ("energy", MINUTES)]:
            for level in levels:
                seconds = 1200 if axis == "number" else level * 60
                for trial in range(1, 21):
                    idx, c, e = db[f"{axis}_{level}_{trial}"]
                    idx = idx.astype(int)
                    travel = mat[np.ix_(idx, idx)]
                    for mode, energy in [
                        ("same", np.full(len(c), seconds * 600)),
                        ("diff", e),
                    ]:
                        yield (
                            (axis, level, trial, mode),
                            Scenario(energy, c, travel, seconds),
                        )


if __name__ == "__main__":
    generate()
    print(DATA, sum(1 for _ in cases()), "instances")
