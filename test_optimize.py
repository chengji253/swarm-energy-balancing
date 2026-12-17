"""Run with python -m unittest test_optimize. No project datasets needed."""

import unittest
from importlib.util import find_spec
from itertools import permutations, product

import numpy as np

from model import Scenario, costs, evaluate
from optimize import _counts, _decompose, objective, solve


def small_case():
    s = Scenario([73500, 66100, 71320], [500, 600, 703], 1 - np.eye(3), 120)
    return s, np.tile(np.arange(3), (3, 1))


class TestOptimize(unittest.TestCase):
    def test_visit_count_equivalence(self):
        rng = np.random.default_rng(42)
        n, q = 20, 11
        s = Scenario(rng.uniform(1, 3, n), rng.uniform(4, 8, n), 1 - np.eye(n), 1)
        seed = np.array([rng.permutation(n) for _ in range(q)])
        counts = _counts(seed)
        p = _decompose(s, counts, q)
        np.testing.assert_array_equal(_counts(p), counts)
        self.assertAlmostEqual(objective(s, seed), objective(s, p))
        np.testing.assert_array_equal(np.sort(p, axis=1), np.tile(np.arange(n), (q, 1)))

    def test_analytical_two_segment_lp(self):
        # Equal batteries. Identity then swap eliminates variance. Both drones
        # spend 4.5 J during the one-second move, leaving 95.5 J for hovering.
        s = Scenario([100, 100], [2, 4], 1 - np.eye(2), 30)
        seed = np.array([[0, 1], [0, 1]])
        p, d, info = solve(s, seed)
        np.testing.assert_array_equal(seed, [[0, 1], [0, 1]])
        np.testing.assert_array_equal(p, [[0, 1], [1, 0]])
        np.testing.assert_allclose(d, [95.5 / 6, 95.5 / 6])
        self.assertAlmostEqual(evaluate(s, p, d).lifetime, 1 + 95.5 / 3)
        self.assertEqual(info["solver"], "local")
        self.assertEqual(info["status"], "heuristic")
        self.assertEqual(info["objective"], 0)

    def _check_backend(self, backend):
        s, seed = small_case()
        p, d, info = solve(s, seed, solver=backend, limit=3.0)
        if info["solver"] != backend:
            if backend == "gurobi" and info["status"].startswith("gurobi_license_"):
                self.skipTest(info["status"])
            self.fail(str(info))
        # Independent oracle: enumerate (3!)^3 schedules in the binary formulation.
        best = min(
            np.var(s.c[np.asarray(schedule)].sum(axis=0) / (s.e / s.e.min()))
            for schedule in product(permutations(range(3)), repeat=3)
        )
        self.assertEqual(info["status"], "optimal")
        self.assertEqual(info["fallback"], "")
        self.assertAlmostEqual(info["objective"], best)
        self.assertLessEqual(info["bound"], best + 1e-6)
        self.assertLess(info["gap"], 1e-5)
        self.assertTrue(np.all(s.c[p].T @ d + costs(s, p)[1].sum(axis=0) <= s.e + 1e-6))
        evaluate(s, p, d)

    @unittest.skipUnless(find_spec("pyscipopt"), "optional SCIP backend unavailable")
    def test_scip_matches_exhaustive_search(self):
        self._check_backend("scip")

    @unittest.skipUnless(find_spec("gurobipy"), "optional Gurobi backend unavailable")
    def test_gurobi_matches_exhaustive_search(self):
        self._check_backend("gurobi")

    @unittest.skipUnless(find_spec("pyscipopt"), "optional SCIP backend unavailable")
    def test_scip_start_survives_zero_budget(self):
        s, seed = small_case()
        for kwargs in ({"limit": 0.0}, {"limit": None, "nodes": 0}):
            p, d, info = solve(s, seed, solver="scip", **kwargs)
            self.assertTrue(info["warm_stored"])
            self.assertIn(info["status"], ("timelimit", "totalnodelimit", "optimal"))
            self.assertLessEqual(info["objective"], info["warm_objective"] + 1e-8)
            evaluate(s, p, d)

    def test_infeasible_motion_preserves_q(self):
        s = Scenario([1, 1], [2, 4], 1 - np.eye(2), 1)
        for seed, reason in [
            ([[0, 1]] * 2, "lp_seed"),
            ([[1, 0]] * 2, "lp_stationary"),
        ]:
            p, d, info = solve(s, np.array(seed))
            self.assertEqual(info["fallback"], reason)
            np.testing.assert_array_equal(p, [[0, 1]] * 2)
            self.assertAlmostEqual(evaluate(s, p, d).lifetime, 0.25)
            self.assertEqual(info["objective"], objective(s, p))

    def test_invalid_request(self):
        s, seed = small_case()
        for options in ({"limit": -2}, {"nodes": -1}, {"solver": "unknown"}):
            with self.assertRaises(ValueError):
                solve(s, seed, **options)
        with self.assertRaises(ValueError):
            solve(s, np.zeros_like(seed))


if __name__ == "__main__":
    unittest.main()
