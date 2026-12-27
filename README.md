# Koopman Control Lab

A reproducible synthetic scalar prediction laboratory for polynomial lifting and EDMD-style finite-dimensional operator estimation.

## Implemented
- deterministic scalar nonlinear maps
- polynomial observable dictionaries
- EDMD-style least-squares operator estimation
- one-step prediction and multi-step rollout metrics
- in-domain and out-of-range evaluation
- fixed-seed experiments and CI artifacts

## Completed studies

1. **Primary pilot:** five scalar maps × ten seeds, with one-step in-domain/OOD metrics and 20-step rollouts.
2. **Supplementary state-range study:** three scalar maps × 30 seeds, noisy training targets and one-step in-domain/OOD RMSE.

The two experiments use different protocols and must not be pooled. See [EVALUATION.md](EVALUATION.md), [results/summary.md](results/summary.md), and [supplementary CI artifact](https://github.com/Hafiz-IIT/koopman-control-lab/actions/runs/51772152686).

## Evidence boundary

The fitted matrix is a finite-dimensional regression estimate. No invariant-subspace proof, control/MPC result, physical-system validation, safety guarantee or robotics deployment is claimed.
