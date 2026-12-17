"""HMK position assignment, Set Q and HMA synchronized timing (Sections VI–IX)."""

import math
from dataclasses import dataclass

import numpy as np

from model import costs, evaluate


@dataclass
class Assignment:
    situation: int
    fixed: int
    devices: np.ndarray
    slots: np.ndarray
    max_cost: float
    q_real: float
    q: int


def classify(s):
    """Sort battery and power ranks, identify stationary drones and select Q."""
    devices = np.argsort(-s.e, kind="stable")
    slots = np.argsort(-s.c, kind="stable")
    ratios = s.e[devices] / s.c[slots]
    fixed = int(np.nonzero(ratios <= ratios[-1])[0][0])
    if fixed == s.n - 1:  # situation 1
        return Assignment(1, s.n, devices, slots, 0.0, 1.0, 1)
    # Use the full map for the upper bound, including the initial repositioning.
    delay = s.travel.max()
    power = s.mu * (s.c[:, None] + s.c[None, :]) / 2
    max_cost = float((power * s.travel + (delay - s.travel) * s.c[None, :]).max())
    e, c = s.e[devices[fixed:]], s.c[slots[fixed:]]
    # Eq. 57 with the mean battery proxy. Stable positive root of the quadratic.
    k = c.max() / c.mean()
    if max_cost == 0:
        real = float(len(c))  # degenerate free moves, no finite stationary point
    else:
        real = float(
            k * e.mean() / max_cost / (math.sqrt(k * k + k * e.mean() / max_cost) + k)
        )
    return Assignment(
        2 if fixed else 3, fixed, devices, slots, max_cost, real, max(1, round(real))
    )


def hmk(s, q, group=None):
    """Build a Q-by-N plan. Each row maps drone IDs to distinct position IDs."""
    if q < 1:
        raise ValueError("Q must be positive")
    g = group or classify(s)
    p = np.empty((q, s.n), dtype=int)
    p[:, g.devices[: g.fixed]] = g.slots[: g.fixed]
    if g.fixed == s.n:
        return p
    drones, slots = g.devices[g.fixed :], g.slots[g.fixed :]
    capacity = (s.e[drones] / s.e[drones].sum()) * (s.c[slots].sum() * q)
    loads = s.c[slots]
    # With equal power slots, keep their previous occupant when possible.
    cuts = np.flatnonzero(np.diff(loads)) + 1
    ties = [ix for ix in np.split(np.arange(len(slots)), cuts) if len(ix) > 1]
    prev = np.arange(s.n)
    for row in p:
        rank = np.argsort(-capacity, kind="stable")
        order = drones[rank]
        row[order] = slots
        for ix in ties:
            same = order[ix]
            block = slots[ix]
            keep = np.isin(prev[same], block)
            if keep.any():
                used = prev[same[keep]]
                row[same[keep]] = used
                row[same[~keep]] = block[~np.isin(block, used)]
        prev = row
        capacity[rank] -= loads
    return p


def hma(s, plan):
    # Same hover time for every segment. Shared dt_j includes early-arrival waits.
    _dt, de = costs(s, plan)
    hover = np.min((s.e - de.sum(axis=0)) / s.c[plan].sum(axis=0))
    if hover < 0:
        return None
    return np.full(len(plan), hover)


def schedule(s):
    """Return assignment metadata, positions, hover seconds and energy accounting."""
    g = classify(s)
    p = hmk(s, g.q, g)
    h = hma(s, p)
    if h is None:
        raise ArithmeticError("Infeasible HMK plan at chosen Q")
    return g, p, h, evaluate(s, p, h)


def sweep(s, g, limit=50):
    """Scan Fig. 19's Q range with the same grouping as the selected plan. Infeasible = NaN."""
    # For situation 1/2, preserve the same fixed group as Set Q to isolate the Q effect.
    out = np.full(limit, np.nan)
    for q in range(1, limit + 1):
        p = hmk(s, q, g)
        dt, de = costs(s, p)
        hover = np.min((s.e - de.sum(axis=0)) / s.c[p].sum(axis=0))
        if hover >= 0:
            out[q - 1] = dt.sum() + q * hover
    return out
