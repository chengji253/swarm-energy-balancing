"""Run with python -m unittest test_baselines."""

import unittest
from itertools import combinations, pairwise
from unittest.mock import patch

import numpy as np

import baselines as b
from model import Flight, Scenario


def scenario(e, c, travel=0.0, nominal=100.0):
    return Scenario(e, c, (1 - np.eye(len(c))) * travel, nominal)


def traced(policy, s):
    events = []

    class RecordingFlight(Flight):
        def move(self, new_pos):
            events.append((self.t, new_pos.tolist()))
            super().move(new_pos)

    with patch.object(b, "Flight", RecordingFlight):
        result = policy(s)
    return result, events


def exhaustive_event(e, c, horizon):
    """Independent small-case oracle. Partition time at every pairwise
    intersection and both signed gap thresholds, then test each open interval.
    """
    times = {0.0, horizon}
    for i, j in combinations(range(len(e)), 2):
        if c[i] == c[j]:
            continue
        for gap in (-50_000, 0, 50_000):
            t = (e[i] - e[j] - gap) / (c[i] - c[j])
            if 0 < t < horizon:
                times.add(t)
    ordered = sorted(times)
    for t, end in pairwise(ordered):
        remaining = e - c * ((t + end) / 2)
        hi, lo = remaining.argmax(), remaining.argmin()
        if remaining[hi] - remaining[lo] > 50_000 and c[hi] < c[lo]:
            return t, hi, lo
    return None


class ScheduledTests(unittest.TestCase):
    def test_absolute_quarters_cost_and_waiting(self):
        s = scenario([2000, 1500, 1000], [1, 2, 3], travel=5)
        result, events = traced(b.greedy_one, s)
        self.assertEqual(events, [(25, [2, 1, 0]), (50, [0, 1, 2]), (75, [2, 1, 0])])
        self.assertEqual(result.moves, 3)
        self.assertEqual(result.move_energy, 3 * (15 + 10 + 15))
        self.assertAlmostEqual(result.lifetime, 80 + 1850 / 3)

    def test_richest_with_poorest(self):
        s = scenario([1000, 1800, 700, 1500, 1100, 2000], [1] * 6)
        _, events = traced(b.greedy_one, s)
        self.assertEqual(events[0], (25, [1, 0, 5, 3, 4, 2]))

    def test_skip_busy_deadline(self):
        s = scenario([2000, 1500, 1000], [1, 2, 3], travel=30)
        _, events = traced(b.greedy_one, s)
        self.assertEqual([t for t, _ in events], [25, 75])

    def test_exhaustion_at_and_during_move(self):
        s = scenario([500, 300, 25], [1] * 3, travel=10)
        self.assertEqual(traced(b.greedy_one, s)[1], [])
        s = scenario([500, 300, 28], [1] * 3, travel=10)
        result = b.greedy_one(s)
        self.assertTrue(result.interrupted)
        self.assertEqual(result.moves, 0)
        self.assertEqual(result.lifetime, 27)

    def test_rma_overlapping_assignments_five_drones(self):
        # Every position must have one occupant, even during overlapping swaps.
        s = scenario(
            [736517, 688911, 686188, 757864, 662149],
            [709, 512, 638, 431, 581],
            travel=1,
            nominal=1200,
        )
        _, events = traced(b.rm_a, s)
        self.assertEqual(events[0], (400, [4, 2, 1, 0, 3]))
        self.assertEqual([t for t, _ in events], [400, 800])

    def test_rma_nonidentity_start_and_untouched_bystanders(self):
        f = Flight(scenario([6, 2, 1, 4, 8, 9, 3], [1] * 7))
        f.pos = np.array([5, 0, 1, 6, 2, 4, 3])
        plan = b._replace_leaders(f, np.array([2, 3, 4]))
        self.assertEqual(plan.tolist(), [4, 0, 1, 6, 3, 2, 5])

    def test_small_swarm(self):
        s = scenario([100], [2])
        for policy in (b.greedy_one, b.greedy_two, b.rm_a):
            with self.subTest(policy=policy.__name__):
                result = policy(s)
                self.assertEqual((result.moves, result.lifetime), (0, 50))


class TriggerTests(unittest.TestCase):
    def test_equal_energy_threshold_and_exact_debit(self):
        s = scenario([200_000] * 2, [100, 200], travel=2)
        result, events = traced(b.greedy_two, s)
        self.assertEqual(events, [(500, [1, 0])])
        self.assertEqual(result.move_energy, 900)
        self.assertAlmostEqual(result.lifetime, 502 + (150_000 - 450) / 200)

    def test_large_but_shrinking_gap_waits_until_leader_changes(self):
        s = scenario([200_000, 170_000, 120_000], [400, 100, 200])
        self.assertEqual(b._next_trigger(s.e, s.c, 500), (100, 1, 2))

    def test_simultaneous_threshold_and_extreme_switch(self):
        s = scenario([210_000, 490_000, 430_000], [100, 400, 300])
        self.assertEqual(b._next_trigger(s.e, s.c, 1225), (1100, 0, 1))
        s = scenario([210_000, 120_000], [900, 300])
        self.assertIsNone(b._next_trigger(s.e, s.c, min(s.e / s.c)))

    def test_immediate_zero_duration_swap(self):
        s = scenario([170_000, 100_000], [100, 200])
        result, events = traced(b.greedy_two, s)
        self.assertEqual(events, [(0, [1, 0])])
        self.assertEqual(result.lifetime, 850)

    def test_terminal_threshold_and_equal_powers(self):
        for s in (
            scenario([100_000] * 2, [100, 200]),
            scenario([200_000, 100_000], [100, 100]),
        ):
            self.assertEqual(b.greedy_two(s).moves, 0)

    def test_envelopes_match_independent_pairwise_search(self):
        rng = np.random.default_rng(271828)
        for _ in range(500):
            n = rng.integers(2, 9)
            # Intentional ties at either end and parallel energy trajectories.
            e = rng.integers(1, 50, n) * 10_000.0
            c = rng.integers(1, 10, n) * 100.0
            horizon = float(min(e / c))
            expected = exhaustive_event(e, c, horizon)
            actual = b._next_trigger(e, c, horizon)
            with self.subTest(e=e, c=c):
                if expected is None:
                    self.assertIsNone(actual)
                else:
                    self.assertIsNotNone(actual)
                    self.assertAlmostEqual(actual[0], expected[0])
                    self.assertEqual(actual[1:], expected[1:])


if __name__ == "__main__":
    unittest.main()
