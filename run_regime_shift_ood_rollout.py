"""Long-horizon, disjoint-support evaluation on the piecewise regime-shift map.

Training states are restricted to [-1, 1]. OOD initial states are drawn only
from [-1.5, -1] union [1, 1.5]. Methods share the same training data and
initial states within each seed. Failures are counted at each horizon.
"""
from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path

from koopman_lift import fit_edmd, rollout


HORIZONS = (1, 5, 10, 20)
T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045,
}


def regime_shift(x: float) -> float:
    return 0.78 * x + 0.06 * math.sin(2.0 * x) + (0.08 if x >= 0.25 else -0.08)


def _mean_sd_ci(values: list[float]) -> dict:
    if not values:
        return {"n_seeds": 0, "mean": None, "seed_sd": None, "ci95": None}
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    critical = T_CRIT_95.get(len(values) - 1, 1.96)
    margin = critical * sd / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return {
        "n_seeds": len(values),
        "mean": mean,
        "seed_sd": sd,
        "ci95": [mean - margin, mean + margin],
        "ci_method": "two-sided Student-t across seeds" if len(values) <= 30 else "normal approximation across seeds",
    }


def _actual_trajectory(initial: float, horizon: int) -> list[float]:
    values = []
    state = initial
    for _ in range(horizon):
        state = regime_shift(state)
        if not math.isfinite(state):
            raise OverflowError("actual regime-shift trajectory became non-finite")
        values.append(state)
    return values


def _predict_at_horizon(initial: float, operator, horizon: int) -> float:
    trajectory = rollout(initial, operator, horizon)
    return trajectory[-1][1]


def _sample_ood(rng: random.Random, count: int) -> list[float]:
    values = []
    for _ in range(count):
        if rng.random() < 0.5:
            values.append(rng.uniform(-1.5, -1.0))
        else:
            values.append(rng.uniform(1.0, 1.5))
    return values


def run(seeds=range(30), train_count=120, eval_count=300, noise_sd=0.01, ridge=1e-5):
    seed_list = list(seeds)
    if len(seed_list) < 2 or len(set(seed_list)) != len(seed_list):
        raise ValueError("at least two unique seeds are required")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seed_list):
        raise ValueError("seeds must be integers")
    if isinstance(train_count, bool) or not isinstance(train_count, int) or train_count < 4:
        raise ValueError("train_count must be an integer >= 4")
    if isinstance(eval_count, bool) or not isinstance(eval_count, int) or eval_count < 1:
        raise ValueError("eval_count must be a positive integer")
    if isinstance(noise_sd, bool) or not isinstance(noise_sd, (int, float)) or not math.isfinite(noise_sd) or noise_sd < 0:
        raise ValueError("noise_sd must be finite and non-negative")
    if isinstance(ridge, bool) or not isinstance(ridge, (int, float)) or not math.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be finite and non-negative")

    methods = ("persistence", "affine_edmd_degree_1", "polynomial_edmd_degree_3")
    per_seed = []
    paired = []
    for seed in seed_list:
        train_rng = random.Random(seed * 101 + 11)
        train_states = [train_rng.uniform(-1.0, 1.0) for _ in range(train_count)]
        train_next = [regime_shift(x) + train_rng.gauss(0.0, noise_sd) for x in train_states]
        affine = fit_edmd(train_states, train_next, degree=1, ridge=ridge)
        polynomial = fit_edmd(train_states, train_next, degree=3, ridge=ridge)
        operators = {
            "affine_edmd_degree_1": affine,
            "polynomial_edmd_degree_3": polynomial,
        }
        in_rng = random.Random(seed * 1009 + 31)
        ood_rng = random.Random(seed * 1009 + 47)
        split_starts = {
            "in_domain": [in_rng.uniform(-1.0, 1.0) for _ in range(eval_count)],
            "ood_disjoint": _sample_ood(ood_rng, eval_count),
        }
        for split, starts in split_starts.items():
            for horizon in HORIZONS:
                actual = [_actual_trajectory(x, horizon)[-1] for x in starts]
                predictions = {"persistence": [x for x in starts]}
                failures = {"persistence": 0}
                for model, operator in operators.items():
                    values = []
                    failed = 0
                    for initial in starts:
                        try:
                            values.append(_predict_at_horizon(initial, operator, horizon))
                        except (OverflowError, ValueError, ZeroDivisionError):
                            values.append(None)
                            failed += 1
                    predictions[model] = values
                    failures[model] = failed
                errors_by_model = {}
                for model in methods:
                    valid = [
                        (predictions[model][i] - actual[i]) ** 2
                        for i in range(len(starts))
                        if predictions[model][i] is not None
                    ]
                    errors_by_model[model] = valid
                    per_seed.append({
                        "seed": seed,
                        "split": split,
                        "horizon": horizon,
                        "model": model,
                        "valid_n": len(valid),
                        "failure_n": failures[model],
                        "rmse": math.sqrt(sum(valid) / len(valid)) if valid else None,
                    })
                pairs = (
                    ("affine_edmd_degree_1", "persistence"),
                    ("polynomial_edmd_degree_3", "persistence"),
                    ("polynomial_edmd_degree_3", "affine_edmd_degree_1"),
                )
                for model_a, model_b in pairs:
                    common = [
                        i for i in range(len(starts))
                        if predictions[model_a][i] is not None and predictions[model_b][i] is not None
                    ]
                    if common:
                        rmse_a = math.sqrt(sum((predictions[model_a][i] - actual[i]) ** 2 for i in common) / len(common))
                        rmse_b = math.sqrt(sum((predictions[model_b][i] - actual[i]) ** 2 for i in common) / len(common))
                        difference = rmse_a - rmse_b
                    else:
                        difference = None
                    paired.append({
                        "seed": seed, "split": split, "horizon": horizon,
                        "model_a": model_a, "model_b": model_b,
                        "common_initial_count": len(common),
                        "rmse_difference_a_minus_b": difference,
                    })

    summary = {}
    for split in ("in_domain", "ood_disjoint"):
        summary[split] = {}
        for horizon in HORIZONS:
            summary[split][str(horizon)] = {}
            for model in methods:
                rows = [x for x in per_seed if x["split"] == split and x["horizon"] == horizon and x["model"] == model]
                summary[split][str(horizon)][model] = {
                    **_mean_sd_ci([x["rmse"] for x in rows if x["rmse"] is not None]),
                    "mean_valid_initials": statistics.mean([x["valid_n"] for x in rows]),
                    "total_failures": sum(x["failure_n"] for x in rows),
                }

    paired_summary = {}
    for split in ("in_domain", "ood_disjoint"):
        paired_summary[split] = {}
        for horizon in HORIZONS:
            paired_summary[split][str(horizon)] = {}
            for model_a, model_b in (
                ("affine_edmd_degree_1", "persistence"),
                ("polynomial_edmd_degree_3", "persistence"),
                ("polynomial_edmd_degree_3", "affine_edmd_degree_1"),
            ):
                rows = [
                    x for x in paired
                    if x["split"] == split and x["horizon"] == horizon
                    and x["model_a"] == model_a and x["model_b"] == model_b
                    and x["rmse_difference_a_minus_b"] is not None
                ]
                paired_summary[split][str(horizon)][f"{model_a}_minus_{model_b}"] = _mean_sd_ci(
                    [x["rmse_difference_a_minus_b"] for x in rows]
                )

    return {
        "protocol": {
            "seeds": seed_list,
            "train_count": train_count,
            "eval_initials_per_split": eval_count,
            "training_state_support": [-1.0, 1.0],
            "ood_initial_support": "[-1.5,-1.0] union [1.0,1.5] (disjoint from training support)",
            "noise_sd_training_targets_only": noise_sd,
            "ridge": ridge,
            "horizons": list(HORIZONS),
            "map": "0.78*x + 0.06*sin(2*x) + 0.08 if x >= 0.25 else -0.08",
            "methods": list(methods),
            "paired_design": "same training data and evaluation initial states for all methods within each seed",
        },
        "summary": summary,
        "paired_difference_summary": paired_summary,
        "per_seed": per_seed,
        "paired_per_seed": paired,
        "limitations": [
            "synthetic scalar regime-shift map only",
            "OOD refers to initial-state support, not a new map or unknown dynamics family",
            "linear lifted rollouts are not projected back to the nonlinear observable manifold",
            "no physical-system or control/MPC validation",
            "seed intervals describe variation in this sampling design, not external-validity uncertainty",
        ],
    }


if __name__ == "__main__":
    result = run()
    output = Path("results/regime_shift_disjoint_ood_rollout.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"summary": result["summary"], "paired_difference_summary": result["paired_difference_summary"]}, indent=2, sort_keys=True))
