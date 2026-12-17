"""Sections VI.A and VII.A. Fixed-Q variance minimization followed by a time LP.

The first objective depends only on the integer visit counts X[i,k] = sum_j z[i,j,k].
Their row and column sums are Q. Conversely, this Q-regular bipartite multigraph
has a perfect matching; removing it leaves a (Q-1)-regular graph. Thus X loses no
first-stage solutions. The chosen decomposition affects travel and the second
stage. Greedy tie breaking favors shorter moves. Global lifetime optimality
is outside the scope of the two-stage objective.
"""

from math import isfinite

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog

from model import costs, validate


def objective(s, plan):
    """Population variance of h_i/(e_i/e_min), in W²."""
    return float(np.var(s.c[plan].sum(axis=0) * (s.e.min() / s.e)))


def _counts(plan):
    _q, n = plan.shape
    x = np.zeros((n, n), dtype=int)
    np.add.at(x, (np.arange(n), plan), 1)
    return x


def _decompose(s, counts, q):
    # Each matching minimizes the *current* total travel time, including at j=1.
    x = np.array(counts, dtype=int)
    if (
        x.shape != (s.n, s.n)
        or (x < 0).any()
        or any((x.sum(axis=k) != q).any() for k in (0, 1))
    ):
        raise ValueError("invalid integer visit counts")
    plan = np.empty((q, s.n), dtype=int)
    drones = old = np.arange(s.n)
    for j in range(q):
        _, old = linear_sum_assignment(np.where(x > 0, s.travel[old], np.inf))
        plan[j] = old
        x[drones, old] -= 1
    return plan


def _local(s, seed):
    """Deterministic warm start. Best single pair per segment, up to eight sweeps."""
    plan = seed.copy()
    if s.n < 2:
        return plan, 0
    a = s.e.min() / s.e
    v = s.c[plan].sum(axis=0) * a
    i, k = np.triu_indices(s.n, 1)
    # For a power exchange d, n * change in variance is linear*d + quadratic*d².
    quadratic = a[i] ** 2 + a[k] ** 2 - (a[i] - a[k]) ** 2 / s.n
    moves = 0
    for _ in range(8):
        before = moves
        for row in plan:
            c = s.c[row]
            d = c[k] - c[i]
            g = 2 * a * (v - v.mean())
            delta = d * (g[i] - g[k] + d * quadratic)
            ix = int(delta.argmin())
            if delta[ix] >= -1e-10:
                continue
            u, w = i[ix], k[ix]
            row[u], row[w] = row[w], row[u]
            v[u] += d[ix] * a[u]
            v[w] -= d[ix] * a[w]
            moves += 1
        if before == moves:
            break
    return plan, moves


def _scip(s, warm, limit, nodes):
    from pyscipopt import Model, quicksum

    m = Model()
    m.hideOutput()
    try:
        m.setParam("parallel/maxnthreads", 1)
        m.setParam("lp/threads", 1)
        m.setParam("randomization/randomseedshift", 0)
        # In this Windows build SCIP's wall clock advances in one-second ticks.
        # Use its CPU clock for the subsecond budgets, not the default wall clock.
        m.setParam("timing/clocktype", 1)
        if limit is not None:
            m.setParam("limits/time", float(limit))
        if nodes is not None:
            m.setParam("limits/totalnodes", int(nodes))
        q, n = warm.shape
        I = range(n)
        a = s.e.min() / s.e
        lo, hi = q * s.c.min() * a.min(), q * s.c.max()
        x = [[m.addVar(vtype="I", ub=q) for _ in I] for _ in I]
        center = m.addVar(lb=lo, ub=hi)
        r = [m.addVar(lb=lo - hi, ub=hi - lo) for _ in I]
        var = m.addVar(lb=0)
        # SCIP accepts a linear objective. Use the convex quadratic epigraph.
        for i in I:
            m.addCons(quicksum(x[i]) == q)
            m.addCons(quicksum(x[k][i] for k in I) == q)
            m.addCons(
                quicksum(float(a[i] * s.c[k]) * x[i][k] for k in I) == center + r[i]
            )
        m.addCons(quicksum(r) == 0)
        m.addCons(quicksum(t * t for t in r) <= n * var)
        m.setObjective(var, "minimize")

        start = m.createOrigSol()
        initial = _counts(warm)
        values = (initial @ s.c) * a
        for i, k in zip(*np.nonzero(initial)):
            m.setSolVal(start, x[i][k], int(initial[i, k]))
        m.setSolVal(start, center, float(values.mean()))
        for i, value in enumerate(values - values.mean()):
            m.setSolVal(start, r[i], float(value))
        m.setSolVal(start, var, float(values.var()))
        stored = m.addSol(start)
        m.optimize()
        sol = m.getBestSol()
        chosen = (
            None
            if sol is None
            else np.rint([[m.getSolVal(sol, t) for t in row] for row in x]).astype(int)
        )
        return chosen, str(m.getStatus()), m.getDualbound(), m.getNTotalNodes(), stored
    finally:
        m.freeProb()


def _gurobi(s, warm, limit, nodes):
    import gurobipy as gp

    q, n = warm.shape
    I = range(n)
    a = s.e.min() / s.e
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as m:
            m.Params.Threads = 1
            m.Params.Seed = 0
            m.Params.MIPGap = 0
            if limit is not None:
                m.Params.TimeLimit = limit
            if nodes is not None:
                m.Params.NodeLimit = nodes
            x = m.addVars(n, n, ub=q, vtype=gp.GRB.INTEGER)
            center = m.addVar()
            r = m.addVars(n, lb=-gp.GRB.INFINITY)
            for i in I:
                m.addConstr(x.sum(i, "*") == q)
                m.addConstr(x.sum("*", i) == q)
                m.addConstr(
                    gp.quicksum(a[i] * s.c[k] * x[i, k] for k in I) == center + r[i]
                )
            m.addConstr(r.sum() == 0)
            m.setObjective(gp.quicksum(r[i] * r[i] for i in I) / n, gp.GRB.MINIMIZE)
            initial = _counts(warm)
            for key, v in x.items():
                v.Start = int(initial[key])
            m.optimize()
            labels = {
                gp.GRB.OPTIMAL: "optimal",
                gp.GRB.TIME_LIMIT: "timelimit",
                gp.GRB.NODE_LIMIT: "nodelimit",
                gp.GRB.SUBOPTIMAL: "suboptimal",
            }
            chosen = (
                None
                if not m.SolCount
                else np.rint([[x[i, k].X for k in I] for i in I]).astype(int)
            )
            return (
                chosen,
                labels.get(m.Status, f"status_{m.Status}"),
                m.ObjBound,
                int(m.NodeCount),
                None,
            )


def _durations(s, p):
    # d_j is pure hover time. The reconfiguration durations are fixed for this p.
    _, de = costs(s, p)
    b = s.e - de.sum(axis=0)
    if b.min() < 0:
        return None
    result = linprog(
        -np.ones(len(p)), A_ub=s.c[p].T, b_ub=b, bounds=(0, None), method="highs"
    )
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(f"duration LP failed: {result.message}")
    return np.maximum(0.0, result.x)


def solve(s, seed_plan, *, solver="local", limit=1.0, nodes=None):
    """Return (Q×N permutations, Q hover seconds, flat diagnostics).

    solver is local, scip or gurobi. The optional seconds and node limits apply
    only to the external integer solver (SCIP CPU seconds, Gurobi wall seconds).
    If limit=None, specify nodes to cap work.
    objective/bound/gap refer to the position variance, never the final lifetime.
    gap=(objective-bound)/objective is a fraction; 0 for zero objective. The local
    search only has the nonnegativity bound. 'optimal' is the backend status, so
    inspect fallback as well before attributing a certificate to a returned plan.
    """
    seed = validate(seed_plan, s.n)
    if solver not in ("local", "scip", "gurobi"):
        raise ValueError(f"unknown solver {solver!r}")
    if limit is not None and (not isfinite(limit) or limit < 0):
        raise ValueError("invalid time limit")
    if nodes is not None and (int(nodes) != nodes or nodes < 0):
        raise ValueError("invalid node limit")
    warm, swaps = _local(s, seed)
    counts = _counts(warm)
    backend, status, lb, iterations = "local", "heuristic", 0.0, 0
    fallback, stored = [], None
    if solver != "local":
        try:
            method = _scip if solver == "scip" else _gurobi
            chosen, status, lb, iterations, stored = method(s, warm, limit, nodes)
            backend = solver
        except ImportError:
            status = f"{solver}_unavailable"
            fallback.append("local")
        except Exception as exc:
            # An absent/size-limited Gurobi license is a documented fallback.
            if solver != "gurobi" or getattr(exc, "errno", None) not in (10009, 10010):
                raise
            status = f"gurobi_license_{exc.errno}"
            fallback.append("local")
        else:
            if chosen is None:
                fallback.append("warm_no_incumbent")
            else:
                counts = chosen
    # Retain a feasible incumbent on early stop. Different decompositions can
    # have identical variance. Break such ties by total travel, not LP lifetime.
    permutations = _decompose(s, counts, len(seed))
    candidates = [permutations, warm, seed]
    values = [objective(s, p) for p in candidates]
    best = min(values)

    def distance(p):
        return s.travel[np.vstack((np.arange(s.n), p[:-1])), p].sum()

    plan = min(
        (p for p, v in zip(candidates, values) if v <= best + 1e-10), key=distance
    )
    if values[0] > best + 1e-10:
        fallback.append("warm_better")
    durations = _durations(s, plan)
    if durations is None:
        for name, alternative in [
            ("lp_seed", seed),
            ("lp_stationary", np.tile(np.arange(s.n), (len(seed), 1))),
        ]:
            durations = _durations(s, alternative)
            if durations is not None:
                plan = alternative
                fallback.append(name)
                break
        else:
            raise RuntimeError("stationary plan unexpectedly infeasible")
    value = objective(s, plan)
    bound = max(0.0, min(best, float(lb))) if isfinite(lb) else 0.0
    info = {
        "solver": backend,
        "status": status,
        "objective": value,
        "bound": bound,
        "gap": (value - bound) / value if value > 1e-12 else 0.0,
        "fallback": ",".join(fallback),
        "lp_status": "optimal",
        "iterations": int(iterations),
        "seed_objective": values[2],
        "warm_objective": values[1],
        "warm_swaps": swaps,
        "warm_stored": stored,
    }
    return plan.copy(), durations, info
