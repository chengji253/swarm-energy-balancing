"""Audit the full paired experiment without rerunning either optimizer.

Schedules are replayed from the input arrays. The Q scan uses a separate
batched assignment implementation. Baseline policies are rerun as published
in this directory. Feasibility is not a certificate of global optimality.
"""

import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from baselines import greedy_one, greedy_two, rm_a
from model import Scenario

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "simulation.npz"
OUT = ROOT / "results"
BASELINES = {"Greedy_one": greedy_one, "Greedy_two": greedy_two, "RM_A": rm_a}
METHODS = ("Fixed", *BASELINES, "HMK_HMA", "MIQP_LP")
LEVELS = {"number": (3, 5, *range(10, 101, 10)), "energy": tuple(range(10, 121, 10))}
Q = np.arange(1, 51)
TIME_TOL, ENERGY_TOL = 1e-7, 1e-4


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def near(a, b, field, tol=TIME_TOL):
    diff = abs(float(a) - float(b))
    require(diff <= tol, f"{field}: {a} vs {b}")
    return diff


def indexed(name):
    rows = {}
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        if name.endswith(".csv"):
            reader = csv.DictReader(stream)
            names = reader.fieldnames
            require(names and len(names) == len(set(names)), f"{name} duplicate column")
            if name == "q_sweep.csv":
                require(
                    [x for x in names if x.startswith("t_")] == [f"t_{i}" for i in Q],
                    "Q scan must have exactly t_1 to t_50",
                )
        else:
            reader = map(json.loads, stream)
        for row in reader:
            require(
                None not in row and None not in row.values(), f"{name} incomplete row"
            )
            k = row["axis"], int(row["level"]), int(row["trial"]), row["mode"]
            if name == "bench.csv":
                k += (row["method"],)
            require(k not in rows, f"{name} duplicate key {k}")
            rows[k] = row
    return rows


def scenarios():
    with np.load(DATA, allow_pickle=False) as arrays:
        travel = arrays["travel"]
        require(
            travel.shape == (256, 256)
            and np.isfinite(travel).all()
            and np.array_equal(travel, travel.T)
            and (np.diag(travel) == 0).all()
            and (travel[~np.eye(len(travel), dtype=bool)] > 0).all(),
            "travel matrix",
        )
        for axis, levels in LEVELS.items():
            for level in levels:
                n, seconds = (level, 1200) if axis == "number" else (20, level * 60)
                for trial in range(1, 21):
                    tag = f"{axis}_{level}_{trial}"
                    ids, power, battery = arrays[tag]
                    ix = ids.astype(int)
                    require(
                        len(ids) == n
                        and len(set(ix)) == n
                        and np.array_equal(ix, ids)
                        and ix.min() >= 0
                        and ix.max() < len(travel),
                        f"{tag} site IDs",
                    )
                    require(power.min() >= 400 and power.max() <= 800, f"{tag} power")
                    for mode, e in [
                        ("same", np.full(n, seconds * 600)),
                        ("diff", battery),
                    ]:
                        yield (
                            (axis, level, trial, mode),
                            Scenario(e, power, travel[np.ix_(ix, ix)], seconds, mu=1.5),
                        )


def replay(s, schedule, q, maxima):
    """Replay in time order. Check every move and hover boundary, not just totals."""
    p = np.asarray(schedule["pos"])
    h = np.asarray(schedule["hover"])
    require(
        p.shape == (q, s.n)
        and p.dtype.kind in "iu"
        and (np.sort(p, axis=1) == np.arange(s.n)).all(),
        "invalid permutation",
    )
    require(
        h.shape == (q,)
        and h.dtype.kind in "iuf"
        and np.isfinite(h).all()
        and (h >= 0).all(),
        "invalid times",
    )
    left = s.e.copy()
    previous = np.arange(s.n)
    moves = 0
    move_time = move_energy = hover_energy = 0.0
    for j, (dest, seconds) in enumerate(zip(p, h)):
        distance_time = s.travel[previous, dest]
        dt = float(max(distance_time))
        arrived = s.c[dest]
        cost = distance_time * (s.c[previous] + arrived) * (s.mu / 2)
        cost += (dt - distance_time) * arrived
        for duration, consumption in ((dt, cost), (seconds, seconds * arrived)):
            require(
                not (duration > TIME_TOL and left.min() <= 0),
                f"flight after first exhaustion at stage {j + 1}",
            )
            left -= consumption
            require(left.min() >= -ENERGY_TOL, f"energy deficit at stage {j + 1}")
        moves += int(np.any(previous != dest))
        move_time += dt
        move_energy += float(cost.sum())
        hover_energy += float(seconds * arrived.sum())
        previous = dest
    residue = near(left.min(), 0.0, "first depletion", ENERGY_TOL)
    maxima["terminal_min_abs_J"] = max(maxima["terminal_min_abs_J"], residue)
    return {
        "lifetime": move_time + math.fsum(h),
        "moves": moves,
        "move_time": move_time,
        "move_energy": move_energy,
        "hover_energy": hover_energy,
        "remaining": left.sum(),
        "interrupted": 0,
    }


def set_q(s, row):
    drones = np.argsort(-s.e, kind="stable")
    slots = np.argsort(-s.c, kind="stable")
    ratios = s.e[drones] / s.c[slots]
    frozen = next((i for i, r in enumerate(ratios[:-1]) if r <= ratios[-1]), s.n)
    situation = 1 if frozen == s.n else (2 if frozen else 3)
    if frozen == s.n:
        real, bound = 1.0, 0.0
    else:
        c = s.c[slots[frozen:]]
        rate = s.mu * (s.c[:, None] + s.c[None, :]) / 2
        bound = np.max(s.travel.max() * s.c + s.travel * (rate - s.c))
        ratio = c.max() / c.mean()
        real = math.sqrt(ratio**2 + ratio * s.e[drones[frozen:]].mean() / bound) - ratio
    q = max(1, round(real))
    require(
        int(row["situation"]) == situation and int(row["q"]) == q, "classification/Q"
    )
    near(row["q_real"], real, "Q root")
    near(row["max_cost"], bound, "max cost")
    return q, drones, slots, frozen


def recompute_scan(s, q, drones, slots, frozen):
    """Compute all 50 candidate schedules in parallel, one assignment round at a time."""
    ids, active = drones[frozen:], slots[frozen:]
    load = s.c[active]
    capacity = (
        (Q[:, None] * load.sum()) * (s.e[ids] / s.e[ids].sum()) if len(ids) else None
    )
    blocks = [
        np.flatnonzero(load == x) for x in np.unique(load) if (load == x).sum() > 1
    ]
    previous = np.tile(np.arange(s.n), (len(Q), 1))
    spent = np.zeros_like(previous, dtype=float)
    powers = np.zeros_like(spent)
    transit = np.zeros(len(Q))
    chosen = np.empty((q, s.n), dtype=int)
    for j in range(len(Q)):
        old = previous[j:]
        dest = np.empty_like(old)
        dest[:, drones[:frozen]] = slots[:frozen]
        if len(ids):
            rows = np.arange(len(old))[:, None]
            rank = np.argsort(-capacity[j:], axis=1, kind="stable")
            ordered = ids[rank]
            dest[rows, ordered] = active
            # Among equal-power slots preserve previous occupants, then fill
            # unused slots in rank order. Compare IDs even for split groups.
            for band in blocks:
                people, places = ordered[:, band], active[band]
                kept = old[rows, people]
                match = kept[:, :, None] == places
                kept[~match.any(axis=2)] = np.broadcast_to(places, kept.shape)[
                    ~match.any(axis=1)
                ]
                dest[rows, people] = kept
            capacity[j + rows, rank] -= load
        travel = s.travel[old, dest]
        delay = travel.max(axis=1)
        transit[j:] += delay
        powers[j:] += s.c[dest]
        spent[j:] += (
            travel * (s.mu / 2) * (s.c[old] + s.c[dest])
            + (delay[:, None] - travel) * s.c[dest]
        )
        if j < q:
            chosen[j] = dest[q - 1 - j]
        previous[j:] = dest
    duration = ((s.e - spent) / powers).min(axis=1)
    return (
        np.where(duration < 0, np.nan, transit + Q * duration),
        chosen,
        duration[q - 1],
    )


def audit_case(s, rows, plans, scan, maxima, counts, solver):
    hm = rows["HMK_HMA"]
    q, devices, slots, frozen = set_q(s, hm)
    require(
        q <= 50 and q == int(scan["chosen_q"]) == int(rows["MIQP_LP"]["q"]),
        "selected Q",
    )
    times, expected, h = recompute_scan(s, q, devices, slots, frozen)
    require(np.array_equal(plans["HMK_HMA"]["pos"], expected), "HMK position mismatch")
    require(
        np.all(np.abs(np.asarray(plans["HMK_HMA"]["hover"]) - h) <= TIME_TOL),
        "HMA timing",
    )
    for candidate, t in enumerate(times, 1):
        value = scan[f"t_{candidate}"]
        if np.isnan(t):
            require(value == "", f"expected infeasible Q={candidate}")
            counts["infeasible_q_cells"] += 1
        else:
            diff = near(value, t, f"Q={candidate}")
            maxima["q_cell_abs_s"] = max(maxima["q_cell_abs_s"], diff)
            counts["feasible_q_cells"] += 1
    best = np.nanmax(times)
    best_q = next(i for i, t in enumerate(times, 1) if abs(t - best) < TIME_TOL)
    require(int(scan["best_q"]) == best_q, "best Q")
    near(scan["chosen_t"], times[q - 1], "selected time")
    near(scan["chosen_t"], hm["lifetime"], "selected benchmark time")
    near(scan["best_t"], best, "best time")
    upper = float(s.e.sum() / s.c.sum())
    require(best <= upper + TIME_TOL, "Q sweep exceeds energy bound")
    for name, row in rows.items():
        t = float(row["lifetime"])
        require(0 < t <= upper + TIME_TOL, f"{name} lifetime bound")
        near(row["upper"], upper, "energy bound")
        ms = float(row["elapsed_ms"])
        require(math.isfinite(ms) and ms >= 0, "runtime")
        if name == "Fixed":
            seconds = min(s.e / s.c)
            fields = {
                "lifetime": seconds,
                "moves": 0,
                "move_time": 0.0,
                "move_energy": 0.0,
                "hover_energy": s.c.sum() * seconds,
                "remaining": (s.e - s.c * seconds).sum(),
                "interrupted": 0,
            }
        elif name in BASELINES:
            actual = BASELINES[name](s)
            fields = dict(vars(actual), remaining=actual.remaining.sum())
        else:
            fields = replay(s, plans[name], q, maxima)
            if name == "MIQP_LP":
                p = np.asarray(plans[name]["pos"])
                require(
                    np.all(p[:, devices[:frozen]] == slots[:frozen]), "frozen subgroup"
                )
                require(row["lp_status"] == "optimal", "LP status")
                if frozen < s.n:
                    require(row["solver"] == solver, "solver/config mismatch")
                    e = s.e[devices[frozen:]]
                    load = s.c[p[:, devices[frozen:]]].sum(axis=0)
                    obj = np.var(load * (e.min() / e))
                    near(row["objective"], obj, "position objective")
                    bound = float(row["bound"])
                    require(0 <= bound <= obj + 1e-7, "objective bound")
                    near(row["gap"], (obj - bound) / obj if obj > 1e-12 else 0.0, "gap")
                else:
                    require(
                        row["solver"] == "rule" and row["status"] == "situation1",
                        "fixed swarm rule",
                    )
        for field, value in fields.items():
            energy = field in ("move_energy", "hover_energy", "remaining")
            delta = near(
                row[field], value, f"{name}.{field}", ENERGY_TOL if energy else TIME_TOL
            )
            if field in ("lifetime", "move_time") or energy:
                label = "energy_abs_J" if energy else "timing_abs_s"
                maxima[label] = max(maxima[label], delta)
        balance = math.fsum(
            float(row[x]) for x in ("move_energy", "hover_energy", "remaining")
        )
        gap = near(balance, s.e.sum(), "total energy", ENERGY_TOL)
        maxima["energy_balance_abs_J"] = max(maxima["energy_balance_abs_J"], gap)
        counts[
            "replayed_schedules" if name in ("HMK_HMA", "MIQP_LP") else "baseline_rows"
        ] += 1


def audit():
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    require(config["input_sha256"] == digest, "input checksum mismatch")
    rows, scans, plans = map(indexed, ("bench.csv", "q_sweep.csv", "schedules.jsonl"))
    require(
        len(rows) == 5760 and len(scans) == len(plans) == config["instances"] == 960,
        "expected 960 cases and 5760 method rows",
    )
    counts, maxima, status = Counter(), Counter(), Counter()
    for k, s in scenarios():
        try:
            batch = {name: rows.pop((*k, name)) for name in METHODS}
            audit_case(
                s, batch, plans.pop(k), scans.pop(k), maxima, counts, config["solver"]
            )
            status[batch["MIQP_LP"]["status"]] += 1
            counts["cases"] += 1
            counts["bench_rows"] += len(batch)
        except Exception as exc:
            raise ValueError(f"{k}: {exc}") from exc
    require(not (rows or plans or scans), "unmatched result keys")
    return {
        "passed": True,
        "input_sha256": digest,
        "counts": counts,
        "max_errors": maxima,
        "solver_status": status,
        "tolerances": {"seconds": TIME_TOL, "joules": ENERGY_TOL},
        "scope": "Feasibility, accounting, baseline reruns and HMK-HMA Q=1..50. "
        "No independent solver optimality certificate.",
    }


def main():
    global OUT
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=OUT)
    OUT = parser.parse_args().directory
    path = OUT / "validation.json"
    try:
        report = audit()
    except Exception as exc:
        path.write_text(
            json.dumps({"passed": False, "error": str(exc)}, indent=2), encoding="utf-8"
        )
        raise
    text = json.dumps(report, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
