"""Run paired in-domain and OOD EDMD prediction experiments on synthetic maps."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from koopman_lift import evaluate_prediction_baselines


def transition(family: str, x: float) -> float:
    if family == "linear":
        return 0.85 * x
    if family == "quadratic":
        return 0.65 * x + 0.25 * x * x
    if family == "cubic":
        return 0.70 * x - 0.20 * x ** 3
    raise ValueError(f"unknown family: {family}")


def _mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / max(1, len(values) - 1)
    return mean, math.sqrt(variance)


def run(seeds=range(30), train_count=120, test_count=300, noise_sd=0.01):
    seed_list = list(seeds)
    if len(seed_list) < 2 or len(set(seed_list)) != len(seed_list):
        raise ValueError("at least two unique seeds are required")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seed_list):
        raise ValueError("seeds must be integers")
    if isinstance(train_count, bool) or not isinstance(train_count, int) or train_count < 4:
        raise ValueError("train_count must be an integer >= 4")
    if isinstance(test_count, bool) or not isinstance(test_count, int) or test_count < 1:
        raise ValueError("test_count must be a positive integer")
    if isinstance(noise_sd, bool) or not isinstance(noise_sd, (int, float)) or not math.isfinite(noise_sd) or noise_sd < 0:
        raise ValueError("noise_sd must be finite and non-negative")
    rows = []
    for family in ("linear", "quadratic", "cubic"):
        for seed in seed_list:
            rng = random.Random(seed * 101 + len(family))
            train_x = [rng.uniform(-1.0, 1.0) for _ in range(train_count)]
            train_y = [transition(family, x) + rng.gauss(0.0, noise_sd) for x in train_x]
            in_x = [rng.uniform(-1.0, 1.0) for _ in range(test_count)]
            in_y = [transition(family, x) for x in in_x]
            ood_x = [rng.choice((-1.0, 1.0)) * rng.uniform(1.0, 1.5) for _ in range(test_count)]
            ood_y = [transition(family, x) for x in ood_x]
            in_result = evaluate_prediction_baselines(train_x, train_y, in_x, in_y, degree=3, ridge=1e-5)
            ood_result = evaluate_prediction_baselines(train_x, train_y, ood_x, ood_y, degree=3, ridge=1e-5)
            rows.append({
                "family": family, "seed": seed,
                "in_domain": in_result["models"],
                "ood": ood_result["models"],
            })
    summary = {}
    for family in ("linear", "quadratic", "cubic"):
        summary[family] = {}
        for split in ("in_domain", "ood"):
            summary[family][split] = {}
            for model in ("persistence", "affine_edmd_degree_1", "polynomial_edmd_degree_3"):
                values = [row[split][model]["rmse"] for row in rows if row["family"] == family]
                mean, sd = _mean_std(values)
                summary[family][split][model] = {
                    "mean_rmse": mean,
                    "seed_sd": sd,
                    "n_seeds": len(values),
                }
    return {
        "protocol": {
            "seed_count": len(seed_list), "seeds": seed_list,
            "train_count_per_seed": train_count, "test_count_per_split": test_count,
            "noise_sd_train_only": noise_sd, "train_domain": [-1.0, 1.0],
            "ood_domain": "uniform on [-1.5,-1.0] union [1.0,1.5]",
            "ridge": 1e-5, "polynomial_degree": 3,
        },
        "summary": summary,
        "per_seed": rows,
        "limitations": [
            "synthetic scalar maps only",
            "OOD is a declared state-range shift, not a real-world distribution",
            "one-step prediction only; no control or Koopman-invariance guarantee",
            "seed variation is not external-validity uncertainty",
        ],
    }


if __name__ == "__main__":
    result = run()
    output = Path("results/synthetic_edmd_experiment.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
