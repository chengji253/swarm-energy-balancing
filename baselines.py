"""Event-driven policies for the swarm scheduling benchmark.

All policies delegate travel, waiting, and battery exhaustion to Flight. Ties
use ascending drone or slot ID unless the trigger needs a right-hand limit.
"""

from collections.abc import Callable

import numpy as np

from model import Flight, Result, Scenario

GAP_J = 50_000.0
_TOL = 32 * np.finfo(float).eps


def _scheduled(
    s: Scenario, divisions: int, plan: Callable[[Flight], np.ndarray]
) -> Result:
    f = Flight(s)
    for k in range(1, divisions):
        # Deadlines are absolute. A slot missed during transit is skipped,
        # not queued or moved forward by the duration of earlier transitions.
        deadline = s.nominal * k / divisions
        if not f.alive:
            break
        if deadline < f.t - _TOL * max(1.0, f.t):
            continue
        if deadline > f.t:
            f.hover(deadline - f.t)
        if not f.alive:
            break
        dest = plan(f)
        if not np.array_equal(dest, f.pos):
            f.move(dest)
    return f.finish()


def _thirds(f: Flight) -> np.ndarray:
    # The paper specifies groups but not pairings. Match richest to poorest,
    # then second richest to second poorest. One total order keeps them disjoint.
    order = np.argsort(-f.e, kind="stable")
    k = len(order) // 3
    rich, poor = order[:k], order[::-1][:k]
    dest = f.pos.copy()
    dest[rich], dest[poor] = f.pos[poor], f.pos[rich]
    return dest


def greedy_one(s: Scenario) -> Result:
    """Exchange the upper and lower thirds at 1/4, 1/2, 3/4 of nominal time."""
    return _scheduled(s, 4, _thirds)


def _replace_leaders(f: Flight, slots: np.ndarray) -> np.ndarray:
    """Build a single permutation, including cases with overlapping assignments."""
    leaders = np.argsort(-f.e, kind="stable")[: len(slots)]
    dest = f.pos.copy()
    occupant = np.empty_like(dest)
    occupant[dest] = np.arange(len(dest))
    for drone, slot in zip(leaders, slots):
        old, other = dest[drone], occupant[slot]
        dest[drone], dest[other] = slot, old
        occupant[slot], occupant[old] = drone, other
    # The swaps above only construct the final plan. Each affected vehicle
    # travels directly to its destination once, and unrelated vehicles stay put.
    return dest


def rm_a(s: Scenario) -> Result:
    """RM_A variant with two deadlines and three highest-power positions.
    In smaller swarms select all positions. Equal ranks use the ID convention.
    """
    slots = np.argsort(-s.c, kind="stable")[:3]
    return _scheduled(s, 3, lambda f: _replace_leaders(f, slots))


def _next_trigger(
    energy: np.ndarray, power: np.ndarray, horizon: float
) -> tuple[float, int, int] | None:
    """Find the first Greedy_two trigger during uninterrupted hovering.

    The upper and lower envelopes of E_i - P_i*t each use at most n lines.
    Only their intersections with a possible successor and the gap crossing
    matter. At a tie use the right-hand extreme (lowest power at the top,
    highest at the bottom). A rising gap triggers at the right limit of
    50,000 J. Exhaustion takes precedence at the end of the interval.
    """
    t = 0.0
    eps = _TOL * max(GAP_J, float(energy.max()))
    for _ in range(2 * len(energy)):
        remaining = energy - power * t
        hi = int(np.argmin(np.where(remaining >= remaining.max() - eps, power, np.inf)))
        lo = int(
            np.argmax(np.where(remaining <= remaining.min() + eps, power, -np.inf))
        )
        rate = power[lo] - power[hi]
        gap = remaining[hi] - remaining[lo]
        if rate > 0 and gap >= GAP_J - eps:
            return t, hi, lo

        # A slower drain can overtake the maximum, and a faster drain can
        # overtake the minimum. Measure intersection times from the same origin.
        cross_hi = np.full(len(energy), np.inf)
        cross_lo = np.full(len(energy), np.inf)
        np.divide(
            energy[hi] - energy,
            power[hi] - power,
            out=cross_hi,
            where=power < power[hi],
        )
        np.divide(
            energy - energy[lo],
            power - power[lo],
            out=cross_lo,
            where=power > power[lo],
        )
        switch = min(cross_hi.min(), cross_lo.min())
        if rate > 0:
            # Avoid adding a duration to a rounded earlier intersection. A
            # simultaneous switch must resolve its ties before choosing a pair.
            trigger = (GAP_J - (energy[hi] - energy[lo])) / rate
            if trigger < min(switch, horizon) - _TOL * max(1.0, trigger):
                return float(trigger), hi, lo
        if switch >= horizon:
            return None
        t = float(switch)
    raise ArithmeticError("Energy envelope failed to advance")


def greedy_two(s: Scenario) -> Result:
    """Exchange the extreme pair when its energy gap exceeds 50 kJ and grows."""
    f = Flight(s)
    while f.alive:
        event = _next_trigger(f.e, f.power, f.horizon)
        if event is None:
            break
        delay, hi, lo = event
        if delay > 0:
            f.hover(delay)
        if not f.alive:
            break
        dest = f.pos.copy()
        dest[hi], dest[lo] = f.pos[lo], f.pos[hi]
        # The pair is always distinct. Even a cost-free instantaneous swap
        # increases dot(energy, power), so a chain of such swaps cannot cycle.
        f.move(dest)
    return f.finish()
