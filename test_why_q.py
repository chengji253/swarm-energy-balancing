"""Check the four-panel travel-time experiment against direct scheduling."""

import unittest
from dataclasses import replace

import numpy as np

from demo import experiment
from heuristic import classify, sweep
from why_q import BASE, FACTORS, scan


class TestTravelScale(unittest.TestCase):
    def test_scaled_costs_match_independent_scans(self):
        scenario = experiment()
        baseline, energy, choices = scan(scenario)
        for factor, (chosen, best) in zip(FACTORS, choices, strict=True):
            with self.subTest(factor=factor):
                scaled = replace(scenario, travel=scenario.travel * factor)
                group = classify(scaled)
                times = sweep(scaled, group)
                self.assertEqual(chosen, group.q)
                expected = np.flatnonzero(abs(times - np.nanmax(times)) < 1e-7)
                self.assertEqual(best, expected[0] + 1)
                if factor == 1:
                    np.testing.assert_allclose(baseline, times, equal_nan=True)

        q, best = choices[BASE]
        selected = np.array([1, 4, q, 2 * q, best]) - 1
        spent = baseline[selected] * scenario.c.sum() / scenario.e.sum()
        np.testing.assert_allclose(energy.sum(axis=1), 100 * (1 - spent))
