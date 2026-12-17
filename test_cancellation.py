"""Numerical checks for the Trade-off Q derivation in the two READMEs."""

import unittest

from cancellation import coefficients, example, four_drones, sensitivity
from heuristic import classify


class TestCancellation(unittest.TestCase):
    def test_unknown_cancels_before_substitution(self):
        s = four_drones()
        g = classify(s)
        for z in (*s.e, s.e.mean()):
            with self.subTest(z=z):
                row = coefficients(s, g, z)
                a, b, q = row["a"], row["b"], row["root"]
                self.assertAlmostEqual(b / a, 100)
                self.assertAlmostEqual(b - 2 * a * b * q - a * q * q, 0)
                self.assertAlmostEqual(q * q + 2 * b * q, 100)
                self.assertTrue(0 < 10 - q < b)
                self.assertEqual(row["q"], 9)

    def test_mean_and_observed_bottleneck(self):
        d = example()
        self.assertEqual(d["mean_kJ"], 750)
        self.assertEqual(d["bottleneck_kJ"], 700)
        self.assertEqual(d["K_kJ"], 900)
        self.assertEqual(d["A_kJ"], 9)
        roots = {row["z_kJ"]: row["root"] for row in d["rows"]}
        self.assertAlmostEqual(roots[700], 8.797, places=3)
        self.assertAlmostEqual(roots[750], 8.872, places=3)

    def test_proxy_sensitivity_on_bundled_cases(self):
        stats = sensitivity()
        self.assertEqual(stats["cases"], 474)
        self.assertEqual(stats["identical_integer"], 270)
        self.assertEqual(stats["max_integer_span"], 1)
        self.assertAlmostEqual(stats["mean_root_span"], 0.391, places=3)
        self.assertAlmostEqual(stats["max_root_span"], 0.665, places=3)


if __name__ == "__main__":
    unittest.main()
