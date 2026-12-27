import unittest

from run_regime_shift_ood_rollout import run


class RegimeShiftOODRolloutTests(unittest.TestCase):
    def test_runner_reports_disjoint_ood_and_long_horizons(self):
        result = run(seeds=range(3), train_count=30, eval_count=20, noise_sd=0.0)
        self.assertEqual(result["protocol"]["seeds"], [0, 1, 2])
        self.assertIn("disjoint from training support", result["protocol"]["ood_initial_support"])
        self.assertEqual(result["protocol"]["horizons"], [1, 5, 10, 20])
        for split in ("in_domain", "ood_disjoint"):
            for horizon in ("1", "5", "10", "20"):
                self.assertEqual(result["summary"][split][horizon]["polynomial_edmd_degree_3"]["n_seeds"], 3)
                self.assertIn("polynomial_edmd_degree_3_minus_affine_edmd_degree_1",
                              result["paired_difference_summary"][split][horizon])

    def test_runner_is_reproducible_for_fixed_seeds(self):
        a = run(seeds=range(2), train_count=20, eval_count=10, noise_sd=0.0)
        b = run(seeds=range(2), train_count=20, eval_count=10, noise_sd=0.0)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
