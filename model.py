"""Common accounting for equations (1)–(7). Units are J, W, s; positions are zero-based."""

from dataclasses import dataclass

import numpy as np

EPS = 1e-8


@dataclass(frozen=True)
class Scenario:
    e: np.ndarray
    c: np.ndarray
    travel: np.ndarray
    nominal: float
    mu: float = 1.5

    def __post_init__(self):
        for key in ("e", "c", "travel"):
            a = np.asarray(getattr(self, key), dtype=float).copy()
            if not np.isfinite(a).all():
                raise ValueError("non-finite input")
            a.flags.writeable = False
            object.__setattr__(self, key, a)
        n = self.n
        if (
            not n
            or self.e.shape != (n,)
            or self.c.shape != (n,)
            or self.travel.shape != (n, n)
        ):
            raise ValueError("input shape")
        if (
            min(self.e) <= 0
            or min(self.c) <= 0
            or self.mu < 1
            or self.nominal <= 0
            or not np.isfinite([self.nominal, self.mu]).all()
            or np.any(self.travel < 0)
            or np.any(np.diag(self.travel) != 0)
        ):
            raise ValueError("invalid physical parameters")

    @property
    def n(self):
        return self.e.size

    @property
    def upper(self):
        # Under the study's power range, movement draws at least the destination power.
        if self.mu * (self.c.min() + self.c.max()) < 2 * self.c.max() - EPS:
            return float("inf")
        return float(self.e.sum() / self.c.sum())


def validate(plan, n):
    p = np.asarray(plan)
    if (
        p.ndim != 2
        or p.shape[1] != n
        or not len(p)
        or not np.issubdtype(p.dtype, np.integer)
        or np.any(np.sort(p, axis=1) != np.arange(n))
    ):
        raise ValueError("each row must be a permutation of positions")
    return p


def costs(s, plan):
    """Full move plus wait at destination, including the initial repositioning."""
    p = validate(plan, s.n)
    old = np.vstack((np.arange(s.n), p[:-1]))
    flight = s.travel[old, p]
    dt = flight.max(axis=1)
    de = s.mu * (s.c[old] + s.c[p]) * 0.5 * flight + (dt[:, None] - flight) * s.c[p]
    return dt, de


@dataclass
class Result:
    lifetime: float
    moves: int
    move_time: float
    move_energy: float
    hover_energy: float
    remaining: np.ndarray
    interrupted: bool = False

    def check(self, s):
        if (
            not np.isfinite(self.lifetime)
            or self.lifetime <= 0
            or self.lifetime > s.upper + 1e-5
        ):
            raise ArithmeticError(
                ("lifetime outside energy bound", self.lifetime, s.upper)
            )
        if (
            abs(float(self.remaining.min())) > 1e-4
            or self.move_time > self.lifetime + EPS
        ):
            raise ArithmeticError("first depletion or time constraint")
        if not np.isclose(
            self.remaining.sum() + self.move_energy + self.hover_energy,
            s.e.sum(),
            rtol=1e-10,
            atol=1e-4,
        ):
            raise ArithmeticError("energy accounting")
        return self


class Flight:
    """Event engine for online rules. A failed move ends the mission at first depletion."""

    def __init__(self, s):
        self.s = s
        self.pos = np.arange(s.n)
        self.e = s.e.copy()
        self.t = self.move_time = self.move_energy = self.hover_energy = 0.0
        self.moves = 0
        self.alive = True
        self.interrupted = False

    @property
    def power(self):
        return self.s.c[self.pos]

    @property
    def horizon(self):
        return max(0.0, float(np.min(self.e / self.power)))

    def _spend(self, de, dt):
        self.e -= de
        self.t += dt
        if self.e.min() < -1e-4:
            raise ArithmeticError("battery overdrawn")
        np.maximum(self.e, 0.0, out=self.e)
        self.alive = self.e.min() > EPS

    def hover(self, seconds):
        if not np.isfinite(seconds) or seconds < -EPS:
            raise ValueError("invalid hovering time")
        if not self.alive:
            return
        stop = self.horizon
        dt = min(stop, max(0.0, seconds))
        de = self.power * dt
        self.hover_energy += float(de.sum())
        self._spend(de, dt)
        if dt == stop:
            self.alive = False

    def move(self, new_pos):
        if not self.alive:
            return
        p = validate(np.asarray(new_pos)[None, :], self.s.n)[0].copy()
        if np.array_equal(p, self.pos):
            return
        travel = self.s.travel[self.pos, p]
        end = float(travel.max())
        moving = self.s.mu * 0.5 * (self.power + self.s.c[p])
        waiting = self.s.c[p]
        left = self.e - moving * travel
        empty_at = np.where(left <= 0, self.e / moving, travel + left / waiting)
        dt = min(end, float(empty_at.min()))
        de = moving * np.minimum(travel, dt) + waiting * np.maximum(0.0, dt - travel)
        self.move_time += dt
        self.move_energy += float(de.sum())
        self._spend(de, dt)
        self.interrupted = dt < end - EPS
        if self.interrupted:
            self.alive = False
        else:
            self.pos = p
            self.moves += 1

    def finish(self):
        self.hover(self.horizon)
        return Result(
            self.t,
            self.moves,
            self.move_time,
            self.move_energy,
            self.hover_energy,
            self.e.copy(),
            self.interrupted,
        ).check(self.s)


def evaluate(s, plan, durations):
    """Evaluate a complete offline schedule, rejecting infeasible/intermediate stops."""
    p = validate(plan, s.n)
    times = np.asarray(durations, dtype=float)
    if times.shape != (len(p),) or not np.isfinite(times).all() or np.any(times < -EPS):
        raise ValueError("invalid segment times")
    times = np.maximum(times, 0)
    dt, de = costs(s, p)
    used = s.c[p] * times[:, None]
    remaining = s.e - de.sum(axis=0) - used.sum(axis=0)
    moved = np.any(p != np.vstack((np.arange(s.n), p[:-1])), axis=1)
    return Result(
        float(dt.sum() + times.sum()),
        int(moved.sum()),
        float(dt.sum()),
        float(de.sum()),
        float(used.sum()),
        remaining,
    ).check(s)
