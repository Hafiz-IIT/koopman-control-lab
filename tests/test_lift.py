import unittest

from koopman_lift import fit_edmd, lift, linear_step, predict_state, rollout


class LiftTests(unittest.TestCase):
    def test_polynomial_lift_includes_constant(self):
        self.assertEqual(lift(2.0), (1.0, 2.0, 4.0, 8.0))

    def test_step(self):
        self.assertEqual(linear_step((1.0, 2.0, 3.0), 0.5), (0.5, 1.0, 1.5))

    def test_non_finite_state_rejected(self):
        with self.assertRaises(ValueError):
            lift(float("nan"))

    def test_edmd_fits_simple_scalar_contraction(self):
        states = [0.0, 1.0, 2.0, 3.0, 4.0]
        next_states = [0.0, 0.9, 1.8, 2.7, 3.6]
        operator = fit_edmd(states, next_states, degree=1, ridge=1e-10)
        self.assertAlmostEqual(predict_state(2.0, operator), 1.8, places=5)

    def test_edmd_rejects_mismatched_or_short_pairs(self):
        with self.assertRaises(ValueError):
            fit_edmd([1.0, 2.0], [1.0], degree=1)
        with self.assertRaises(ValueError):
            fit_edmd([1.0], [1.0], degree=1)

    def test_edmd_rejects_singular_unregularized_design(self):
        with self.assertRaisesRegex(ValueError, "singular"):
            fit_edmd([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], degree=1, ridge=0.0)

    def test_rollout_rejects_invalid_step_count(self):
        operator = ((1.0, 0.0), (0.0, 0.9))
        with self.assertRaises(ValueError):
            rollout(1.0, operator, True)

    def test_prediction_rejects_non_finite_operator(self):
        with self.assertRaises(ValueError):
            predict_state(1.0, ((1.0, 0.0), (0.0, float("inf"))))


if __name__ == "__main__":
    unittest.main()
