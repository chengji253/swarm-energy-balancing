import unittest

import numpy as np
from scipy.sparse.csgraph import dijkstra

from demo import enumerate_plans, experiment
from heuristic import classify, hma, hmk, schedule, sweep
from model import Flight, Scenario, costs
from scenarios import CELL, DATA, SPEED, astar, cases, grid_graph


class TestModel(unittest.TestCase):
    def test_heterogeneous_arrivals(self):
        t = np.array([[0, 1, 3, 4], [1, 0, 2, 2], [3, 2, 0, 2], [4, 2, 2, 0]])
        s = Scenario([100] * 4, [4, 6, 8, 5], t, 10, 1.5)
        p = np.array([[1, 2, 0, 3], [1, 2, 0, 3]])
        dt, de = costs(s, p)
        np.testing.assert_allclose(dt, [3, 0])
        np.testing.assert_allclose(de[0], [7.5 + 12, 21 + 8, 27, 15])
        np.testing.assert_allclose(de[1], 0)
        flight = Flight(s)
        flight.move(p[0])
        np.testing.assert_allclose(flight.e, s.e - de[0])
        self.assertTrue(flight.alive)

    def test_exhaustion_in_wait(self):
        s = Scenario([100, 100, 3], [4, 6, 2], 4 * (1 - np.eye(3)), 10)
        f = Flight(s)
        f.move([1, 0, 2])
        r = f.finish()
        self.assertEqual(r.lifetime, 1.5)
        self.assertTrue(r.interrupted)
        self.assertEqual(r.moves, 0)

    def test_exhaustion_in_transit(self):
        s = Scenario([3, 100], [2, 4], 5 * (1 - np.eye(2)), 10)
        f = Flight(s)
        f.move([1, 0])
        self.assertAlmostEqual(f.finish().lifetime, 3 / 4.5)
        self.assertIsNone(hma(s, [[1, 0]]))

    def test_invalid_assignment(self):
        with self.assertRaises(ValueError):
            costs(experiment(), [[1, 1, 0]])

    def test_free_ideal(self):
        s = Scenario([4] * 3, [2, 1, 1], np.zeros((3, 3)), 2)
        _, _, _, result = schedule(s)
        self.assertAlmostEqual(result.lifetime, 3)

    def test_nominal_exhaustive(self):
        s = experiment()
        g, _p, _h, r = schedule(s)
        self.assertEqual(g.q, 3)
        self.assertEqual(r.moves, 2)
        self.assertAlmostEqual(r.lifetime, 20 + 3 * (80000 - 8800) / 1180)
        data = list(enumerate_plans(s, 3))
        self.assertEqual(len(data), 216)
        self.assertAlmostEqual(max(x[0] for x in data), 202.033898305)
        self.assertAlmostEqual(sweep(s, g)[2], r.lifetime)

    def test_three_situations(self):
        for idx, c, e, static in [
            (1, [7, 6, 1], [84, 61, 10], 3),
            (2, [7, 6, 1], [84, 24, 5], 1),
            (3, [7, 6, 1], [40, 40, 10], 0),
        ]:
            s = Scenario(e, c, np.zeros((3, 3)), 10)
            g = classify(s)
            self.assertEqual(g.situation, idx)
            self.assertEqual(g.fixed, static)
            p = hmk(s, 10, g)
            np.testing.assert_array_equal(
                p[:, :static], np.tile(np.arange(static), (10, 1))
            )

    def test_pairing_and_replay(self):
        examples = list(cases())
        self.assertEqual(len(examples), 960)
        for (ka, a), (kb, b) in zip(examples[::2], examples[1::2]):
            self.assertEqual(ka[:3], kb[:3])
            self.assertTrue(
                np.array_equal(a.travel, b.travel) and np.array_equal(a.c, b.c)
            )
        for _, s in examples[::23]:
            g, p, h, r = schedule(s)
            f = Flight(s)
            for row, seconds in zip(p, h):
                f.move(row)
                f.hover(seconds)
            self.assertAlmostEqual(r.lifetime, f.t, places=5)
            np.testing.assert_allclose(r.remaining, f.e, atol=1e-5)
            np.testing.assert_array_equal(
                np.sort(p, axis=1), np.tile(np.arange(s.n), (g.q, 1))
            )

    def test_metric(self):
        # Eight-neighbor A* must agree with an independent shortest-path solver.
        from scipy.sparse import csr_matrix

        with np.load(DATA) as db:
            g = grid_graph(db["free"])
            ix = {node: i for i, node in enumerate(g)}
            edges = [(ix[node], ix[v], w) for node in g for v, w in g[node]]
            a, b, v = zip(*edges)
            matrix = csr_matrix((v, (a, b)), shape=(len(g), len(g)))
            sites = [ix[tuple(x)] for x in (db["sites_m"] / CELL).astype(int)]
            expected = dijkstra(matrix, indices=sites)[:, sites] * CELL / SPEED
            np.testing.assert_allclose(db["travel"], expected)
        blocked = np.array([[1, 0], [0, 1]], dtype=bool)
        with self.assertRaises(ValueError):
            astar(grid_graph(blocked), (0, 0), (1, 1))


if __name__ == "__main__":
    unittest.main()
