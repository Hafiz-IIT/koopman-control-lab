# Koopman Control Lab

A reproducible synthetic scalar prediction laboratory for polynomial lifting and EDMD-style finite-dimensional operator estimation.

## Implemented
- deterministic scalar nonlinear maps, including a piecewise regime shift
- polynomial observable dictionaries
- EDMD-style least-squares operator estimation
- one-step prediction and multi-step rollout metrics
- in-domain and disjoint-support OOD initial-state evaluation
- paired multi-seed model comparisons and numerical-failure reporting
- fixed-seed experiments and CI artifacts

## Completed studies

1. **Primary pilot:** five scalar maps × ten seeds, with one-step in-domain/OOD metrics and 20-step rollouts.
2. **Supplementary state-range study:** three scalar maps × 30 seeds, noisy training targets and one-step in-domain/OOD RMSE.
3. **Regime-shift rollout study:** one piecewise map × 30 seeds, 300 in-domain and 300 disjoint-support OOD initial states per seed, horizons 1/5/10/20.

In the third study, affine EDMD had the lowest OOD RMSE at horizons 5–20. At horizon 20, RMSE was 0.3584 for affine EDMD, 0.5665 for degree-three EDMD, and 0.6383 for persistence. The paired degree-three-minus-affine difference was +0.2082 (95% Student-t interval [0.1326, 0.2838] across seeds). [Archived CI run](https://github.com/Hafiz-IIT/koopman-control-lab/actions/runs/52156850538).

The three experiments use distinct protocols and must not be pooled. See [EVALUATION.md](EVALUATION.md), [results/summary.md](results/summary.md), and the CI artifacts.

## Evidence boundary

The fitted matrix is a finite-dimensional regression estimate. OOD refers to initial-state support only, not an unseen dynamics map. No invariant-subspace proof, control/MPC result, physical-system validation, safety guarantee or robotics deployment is claimed.
