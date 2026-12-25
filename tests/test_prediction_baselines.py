import unittest

from koopman_lift import evaluate_prediction_baselines


class PredictionBaselineTests(unittest.TestCase):
    def test_affine_edmd_is_compared_with_persistence_on_held_out_pairs(self):
        train_x = [-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]
        train_y = [0.8 * x + 0.1 for x in train_x]
        test_x = [-0.7, -0.1, 0.3, 0.9]
        test_y = [0.8 * x + 0.1 for x in test_x]
        result = evaluate_prediction_baselines(
            train_x, train_y, test_x, test_y, degree=3, ridge=1e-10
        )
        self.assertEqual(result["train_count"], len(train_x))
        self.assertEqual(result["test_count"], len(test_x))
        self.assertLess(result["models"]["affine_edmd_degree_1"]["rmse"], 1e-7)
        self.assertGreater(result["models"]["persistence"]["rmse"], 0.05)
        self.assertIn("polynomial_edmd_degree_3", result["models"])

    def test_invalid_or_empty_held_out_data_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_prediction_baselines([0.0, 1.0], [1.0, 2.0], [], [])
        with self.assertRaises(ValueError):
            evaluate_prediction_baselines([0.0, 1.0], [1.0, 2.0], [0.5], [], degree=1)


if __name__ == "__main__":
    unittest.main()
