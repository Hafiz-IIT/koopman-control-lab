# Evaluation protocol — scalar lifted-dynamics prediction

## Research question
When does a finite-dimensional polynomial EDMD-style model improve one-step and multi-step prediction over persistence and a fitted affine linear baseline on controlled scalar nonlinear systems?

## Systems
Use four smooth maps (cubic contraction, sinusoidal contraction, tanh contraction, and quadratic-affine contraction) plus one piecewise regime-shift map. Publish the exact equations in the experiment source. All in-distribution initial states are sampled uniformly from [-1, 1].

## Protocol
- Ten independent fixed seeds (0–9).
- 600 training transitions, 300 in-distribution test transitions, and 300 out-of-range test transitions per seed and system.
- Out-of-range states are sampled uniformly from [-1.5, 1.5].
- One hundred independent rollout initial states per seed; report 20-step prediction error.
- Compare persistence with EDMD dictionaries of degrees 1, 2, and 3. Degree 1 is the fitted affine linear baseline because the constant observable is included.
- Fix ridge regularization at 1e-8 before evaluation; do not tune on test data.
- Use identical train/test samples across model degrees within each seed.

## Metrics
One-step RMSE and maximum absolute error, out-of-range one-step RMSE, and 20-step rollout RMSE and maximum absolute error. Report per-seed outputs and aggregate mean, sample standard deviation, and 95% t-interval across seeds.

## Scope and limitations
This is a scalar synthetic prediction study. It does not establish an invariant Koopman subspace, control/MPC utility, high-dimensional agent performance, physical-system validity, or safety. Multi-step lifted predictions can leave the image of the lifting map; this is measured as an empirical forecasting error, not interpreted as a valid physical state embedding.

Current status: the library now provides a train-only fitting/held-out evaluation helper comparing persistence, degree-1 affine EDMD, and a selected polynomial EDMD degree. The multi-seed synthetic experiment runner and its aggregate uncertainty report remain separate work; conclusions remain limited to the declared synthetic maps.


## Multi-seed OOD experiment

`run_synthetic_experiment.py` compares persistence, affine EDMD and degree-3 polynomial EDMD across 30 deterministic training seeds for linear, quadratic and cubic scalar maps. Each seed uses separate training transitions and held-out in-domain and out-of-domain state ranges. The CI workflow executes the experiment and archives per-seed outputs and aggregate RMSE summaries. The OOD range is a declared synthetic state-range shift; it is not a real-world distribution. These are one-step prediction results and do not establish Koopman invariance or control performance.
