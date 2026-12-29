# Roadmap

## Completed
- [x] Scalar nonlinear synthetic maps and polynomial observable dictionaries
- [x] EDMD-style least-squares fitting and persistence/affine/degree-3 baselines
- [x] Five-map × ten-seed primary pilot
- [x] Three-map × 30-seed state-range study
- [x] Piecewise regime-shift, 30-seed multi-horizon rollout study
- [x] Per-seed paired summaries, uncertainty intervals, numerical-failure reporting and CI artifacts

## Remaining research work
1. Add a multi-dimensional benchmark and report scaling with state dimension and dictionary size.
2. Compare regularization and basis selection on a validation set, never the test set.
3. Add stochastic observation/process noise and quantify operator-estimation uncertainty.
4. Compare against nonlinear autoregressive and neural predictors under matched data/compute budgets.
5. Evaluate control relevance only with an explicit controlled system, controller and matched baselines.
6. Independently reproduce the frozen experiment and verify manuscript tables against archived raw outputs.

Current evidence is synthetic scalar prediction. State-range OOD is not unseen-dynamics OOD. No Koopman-invariance, control utility, physical-system or safety claim is made.
