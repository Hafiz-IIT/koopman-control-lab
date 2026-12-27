# Status

Three synthetic scalar prediction studies are completed in CI:

1. **Primary five-map EDMD pilot:** 10 seeds, one-step in-domain/OOD metrics and 20-step rollouts.
2. **Supplementary three-map state-range experiment:** 30 seeds, noisy training targets and one-step in-domain/OOD RMSE.
3. **Piecewise regime-shift long-horizon experiment:** 30 seeds, training states in [-1,1], 300 in-domain and 300 disjoint-support OOD initial states per seed, with RMSE at horizons 1/5/10/20.

In the third study's OOD split, affine EDMD had the lowest RMSE at horizons 5, 10 and 20. At horizon 20, RMSE was 0.3584 for affine EDMD, 0.5665 for degree-three EDMD and 0.6383 for persistence. The paired degree-three-minus-affine difference was +0.2082 (95% Student-t interval [0.1326, 0.2838] across seeds). See [CI run 52156850538](https://github.com/Hafiz-IIT/koopman-control-lab/actions/runs/52156850538).

The three protocols are separate and must not be pooled. All are synthetic scalar prediction studies only. The fitted matrix is a finite-dimensional regression estimate; no invariant-subspace proof, control/MPC result, physical-system validation, safety guarantee or robotics deployment is claimed.
