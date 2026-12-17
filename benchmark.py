"""Rebuild both sweeps; run in a separate directory when comparing solver budgets."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import hashlib
import importlib.metadata as meta
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from baselines import greedy_one, greedy_two, rm_a
from heuristic import classify, hmk, schedule, sweep
from model import Flight, Scenario, evaluate
from optimize import _durations, solve
from scenarios import BASE, DATA, cases, generate


def write_csv(file, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def two_stage(s, solver, limit):
    g = classify(s)
    seed = hmk(s, g.q, g)
    if g.fixed == 0:
        return solve(s, seed, solver=solver, limit=limit)
    # Reassemble positions in the original coordinate system before the global LP.
    # There is one common transition clock even when a group is frozen.
    if g.fixed == s.n:
        diag = {
            "solver": "rule",
            "status": "situation1",
            "lp_status": "optimal",
            "fallback": "",
        }
        return seed, _durations(s, seed), diag
    i, j = g.devices[g.fixed :], g.slots[g.fixed :]
    sub = Scenario(s.e[i], s.c[j], s.travel[np.ix_(j, j)], s.nominal, s.mu)
    ranks = np.argsort(j)
    local = np.searchsorted(j[ranks], seed[:, i])
    partial, _, info = solve(sub, ranks[local], solver=solver, limit=limit)
    seed[:, i] = j[partial]
    return seed, _durations(s, seed), info


def benchmark_case(args):
    key, s, solver, limit, only_solver = args
    axis, level, trial, mode = key
    tag = {"axis": axis, "level": level, "trial": trial, "mode": mode}
    rows = []
    schedules = dict(tag)

    def log(name, r, start, q=None, **extra):
        rows.append(
            dict(
                **tag,
                method=name,
                lifetime=r.lifetime,
                elapsed_ms=(perf_counter() - start) * 1000,
                moves=r.moves,
                move_time=r.move_time,
                move_energy=r.move_energy,
                hover_energy=r.hover_energy,
                remaining=float(r.remaining.sum()),
                interrupted=int(r.interrupted),
                upper=s.upper,
                q=q,
                **extra,
            )
        )

    if not only_solver:
        for name, func in [
            ("Fixed", lambda a: Flight(a).finish()),
            ("Greedy_one", greedy_one),
            ("Greedy_two", greedy_two),
            ("RM_A", rm_a),
        ]:
            start = perf_counter()
            log(name, func(s), start)
        start = perf_counter()
        g, p, h, result = schedule(s)
        log(
            "HMK_HMA",
            result,
            start,
            g.q,
            situation=g.situation,
            q_real=g.q_real,
            max_cost=g.max_cost,
        )
        schedules["HMK_HMA"] = {"pos": p.tolist(), "hover": h.tolist()}
        times = sweep(s, g)
        if g.q <= len(times) and not np.isclose(
            result.lifetime, times[g.q - 1], atol=1e-6
        ):
            raise ArithmeticError("Set Q mismatch")
        best = np.nanmax(times)
        best_q = np.where(np.abs(times - best) < 1e-7)[0][0] + 1
        scan = dict(
            **tag,
            chosen_q=g.q,
            best_q=best_q,
            chosen_t=result.lifetime,
            best_t=best,
            **{f"t_{j}": t if np.isfinite(t) else "" for j, t in enumerate(times, 1)},
        )
    else:
        scan = {}
    start = perf_counter()
    p, h, info = two_stage(s, solver, limit)
    log("MIQP_LP", evaluate(s, p, h), start, len(p), **info)
    if solver != "local" and info["solver"] == "local":
        raise RuntimeError("Requested optimizer unavailable: " + str(info))
    schedules["MIQP_LP"] = {"pos": p.tolist(), "hover": h.tolist()}
    return rows, scan, schedules


def run(destination, solver, seconds, jobs, cross=False, tiny=False):
    if not DATA.exists():
        generate()
    start = perf_counter()
    inputs = [
        (k, s, solver, seconds, cross)
        for k, s in cases()
        if (
            not cross
            or (
                k[0] == "number" and k[1] in (3, 5, 10) and k[2] == 1 and k[3] == "diff"
            )
        )
        and (not tiny or (k[2] == 1 and k[1] in (3, 10, 20, 100)))
    ]
    destination.mkdir(exist_ok=True, parents=True)
    results, scans, plans = [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for j, (rows, scan, stored) in enumerate(pool.map(benchmark_case, inputs), 1):
            results.extend(rows)
            if scan:
                scans.append(scan)
            plans.append(stored)
            if j % 40 == 0 or cross or j == len(inputs):
                print(f"{j}/{len(inputs)}  {perf_counter() - start:.1f} s", flush=True)
    write_csv(destination / "bench.csv", results)
    if scans:
        write_csv(destination / "q_sweep.csv", scans)
    with (destination / "schedules.jsonl").open("w", encoding="utf8") as f:
        for p in plans:
            print(json.dumps(p, separators=(",", ":")), file=f)
    config = {
        "solver": solver,
        "limit_seconds": seconds,
        "jobs": jobs,
        "instances": len(inputs),
        "input_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "elapsed_s": perf_counter() - start,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": {
            n: meta.version(n)
            for n in ("numpy", "scipy", "matplotlib", "pyscipopt", "gurobipy")
            if any(d.name.lower() == n for d in meta.distributions())
        },
    }
    (destination / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--solver", choices=["local", "scip", "gurobi"], default="scip")
    a.add_argument("--limit", type=float, default=1.5)
    a.add_argument("--jobs", type=int, default=7)
    a.add_argument(
        "--output", type=Path, help="default: runs/full, runs/tiny or runs/cross"
    )
    a.add_argument(
        "--cross",
        action="store_true",
        help="only three small diff instances, first trial",
    )
    a.add_argument(
        "--tiny", action="store_true", help="smoke test in a separate directory"
    )
    args = a.parse_args()
    folder = "cross" if args.cross else "tiny" if args.tiny else "full"
    run(
        args.output or BASE / "runs" / folder,
        args.solver,
        args.limit,
        args.jobs,
        args.cross,
        args.tiny,
    )
