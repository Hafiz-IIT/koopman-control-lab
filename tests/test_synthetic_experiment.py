import unittest

from run_synthetic_experiment import run


class SyntheticEDMDExperimentTests(unittest.TestCase):
    def test_runner_reports_all_map_families_and_splits(self):
        result = run(seeds=range(3), train_count=20, test_count=30, noise_sd=0.0)
        self.assertEqual(result["protocol"]["seed_count"], 3)
        self.assertEqual(set(result["summary"]), {"linear", "quadratic", "cubic"})
        for family in result["summary"].values():
            self.assertIn("in_domain", family)
            self.assertIn("ood", family)
            self.assertEqual(family["ood"]["polynomial_edmd_degree_3"]["n_seeds"], 3)

    def test_runner_is_reproducible_for_fixed_seeds(self):
        a = run(seeds=range(2), train_count=15, test_count=20)
        b = run(seeds=range(2), train_count=15, test_count=20)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
