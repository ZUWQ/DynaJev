"""Combine paired Snake format runs and quantify whether fast-only stays best."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any


FAST_MODE = "fast_handoff"
METRICS = ("reward", "steps")


def _quantile(sorted_values: list[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return (
        sorted_values[lower] * (1 - fraction)
        + sorted_values[upper] * fraction
    )


def _interval(values: list[float]) -> list[float]:
    ordered = sorted(values)
    return [_quantile(ordered, 0.025), _quantile(ordered, 0.975)]


def _exact_sign_flip_pvalue(differences: list[float]) -> float:
    """Two-sided paired randomization p-value under exchangeability."""
    observed = abs(statistics.mean(differences))
    extreme = 0
    total = 2 ** len(differences)
    for signs in itertools.product((-1, 1), repeat=len(differences)):
        candidate = abs(
            statistics.mean(
                sign * difference
                for sign, difference in zip(signs, differences, strict=True)
            )
        )
        extreme += int(candidate >= observed - 1e-12)
    return extreme / total


def _load(paths: list[Path]) -> tuple[list[str], list[int], list[dict[str, Any]], dict[str, Any]]:
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    manifests = [document["manifest"] for document in documents]
    reference = manifests[0]
    invariant_keys = (
        "protocol",
        "modes",
        "difficulty",
        "max_steps",
        "budgets",
        "fresh_plan_each_timestep",
        "model",
        "jev_substitution",
    )
    for manifest in manifests[1:]:
        for key in invariant_keys:
            if manifest[key] != reference[key]:
                raise ValueError(f"Incompatible manifests for {key!r}")

    results = [result for document in documents for result in document["results"]]
    modes = list(reference["modes"])
    seeds = sorted({int(result["input_seed"]) for result in results})
    expected = {(mode, seed) for mode in modes for seed in seeds}
    observed = [(result["mode"], int(result["input_seed"])) for result in results]
    if len(observed) != len(set(observed)):
        raise ValueError("Duplicate mode/seed result")
    missing = expected - set(observed)
    extra = set(observed) - expected
    if missing or extra:
        raise ValueError(f"Incomplete paired matrix; missing={missing}, extra={extra}")
    return modes, seeds, results, reference


def analyze(
    paths: list[Path], bootstrap_samples: int, bootstrap_seed: int
) -> dict[str, Any]:
    modes, seeds, results, manifest = _load(paths)
    by_key = {
        (result["mode"], int(result["input_seed"])): result
        for result in results
    }
    rng = random.Random(bootstrap_seed)
    bootstrap_means = {
        metric: {mode: [] for mode in modes} for metric in METRICS
    }
    bootstrap_fast_deltas = {
        metric: {mode: [] for mode in modes if mode != FAST_MODE}
        for metric in METRICS
    }
    top_counts = {
        metric: {"unique_highest": 0, "tied_for_highest": 0}
        for metric in METRICS
    }
    for _ in range(bootstrap_samples):
        sampled = [rng.choice(seeds) for _ in seeds]
        for metric in METRICS:
            means = {
                mode: statistics.mean(by_key[(mode, seed)][metric] for seed in sampled)
                for mode in modes
            }
            for mode, value in means.items():
                bootstrap_means[metric][mode].append(value)
            fast_value = means[FAST_MODE]
            maximum = max(means.values())
            leaders = [mode for mode, value in means.items() if value == maximum]
            if FAST_MODE in leaders:
                top_counts[metric]["tied_for_highest"] += 1
                top_counts[metric]["unique_highest"] += int(len(leaders) == 1)
            for mode in modes:
                if mode != FAST_MODE:
                    bootstrap_fast_deltas[metric][mode].append(
                        fast_value - means[mode]
                    )

    by_mode = {}
    for mode in modes:
        cases = [by_key[(mode, seed)] for seed in seeds]
        total_steps = sum(case["steps"] for case in cases)
        by_mode[mode] = {
            "episodes": len(cases),
            "mean_reward": statistics.mean(case["reward"] for case in cases),
            "reward_sample_sd": statistics.stdev(case["reward"] for case in cases),
            "mean_reward_bootstrap_95_ci": _interval(
                bootstrap_means["reward"][mode]
            ),
            "mean_steps": statistics.mean(case["steps"] for case in cases),
            "steps_sample_sd": statistics.stdev(case["steps"] for case in cases),
            "mean_steps_bootstrap_95_ci": _interval(
                bootstrap_means["steps"][mode]
            ),
            "survival_success_rate": statistics.mean(
                case["survival_success"] for case in cases
            ),
            "mean_food_collected": statistics.mean(
                case["food_collected"] for case in cases
            ),
            "complete_handoff_step_rate": sum(
                case["complete_handoff_steps"] for case in cases
            )
            / total_steps,
            "grounded_handoff_step_rate": (
                sum(case["grounded_handoff_steps"] for case in cases) / total_steps
                if all(case["grounded_handoff_steps"] is not None for case in cases)
                else None
            ),
            "token_cap_violations": sum(
                case["token_cap_violations"] for case in cases
            ),
            "per_seed_reward": {
                str(seed): by_key[(mode, seed)]["reward"] for seed in seeds
            },
            "per_seed_steps": {
                str(seed): by_key[(mode, seed)]["steps"] for seed in seeds
            },
        }

    paired_fast_vs_mode = {}
    for mode in modes:
        if mode == FAST_MODE:
            continue
        paired_fast_vs_mode[mode] = {}
        for metric in METRICS:
            differences = [
                float(by_key[(FAST_MODE, seed)][metric])
                - float(by_key[(mode, seed)][metric])
                for seed in seeds
            ]
            paired_fast_vs_mode[mode][metric] = {
                "mean_delta_fast_minus_mode": statistics.mean(differences),
                "bootstrap_95_ci": _interval(
                    bootstrap_fast_deltas[metric][mode]
                ),
                "bootstrap_probability_fast_greater": statistics.mean(
                    value > 0 for value in bootstrap_fast_deltas[metric][mode]
                ),
                "wins_ties_losses": {
                    "wins": sum(value > 0 for value in differences),
                    "ties": sum(value == 0 for value in differences),
                    "losses": sum(value < 0 for value in differences),
                },
                "exact_two_sided_sign_flip_pvalue": _exact_sign_flip_pvalue(
                    differences
                ),
            }

    cumulative = []
    for count in range(1, len(seeds) + 1):
        included = seeds[:count]
        reward_means = {
            mode: statistics.mean(
                by_key[(mode, seed)]["reward"] for seed in included
            )
            for mode in modes
        }
        step_means = {
            mode: statistics.mean(
                by_key[(mode, seed)]["steps"] for seed in included
            )
            for mode in modes
        }
        cumulative.append(
            {
                "through_seed": included[-1],
                "n": count,
                "reward_means": reward_means,
                "reward_leaders": [
                    mode
                    for mode, value in reward_means.items()
                    if value == max(reward_means.values())
                ],
                "fast_reward_rank": 1
                + sum(
                    value > reward_means[FAST_MODE]
                    for value in reward_means.values()
                ),
                "step_means": step_means,
                "step_leaders": [
                    mode
                    for mode, value in step_means.items()
                    if value == max(step_means.values())
                ],
                "fast_step_rank": 1
                + sum(
                    value > step_means[FAST_MODE]
                    for value in step_means.values()
                ),
            }
        )

    return {
        "protocol": "snake-format-ablation-paired-extension-analysis-v1",
        "source_summaries": [str(path.resolve()) for path in paths],
        "experiment_manifest": {
            key: manifest[key]
            for key in (
                "protocol",
                "modes",
                "difficulty",
                "max_steps",
                "budgets",
                "model",
                "jev_substitution",
            )
        },
        "seeds": seeds,
        "paired_episodes_per_mode": len(seeds),
        "bootstrap": {
            "samples": bootstrap_samples,
            "seed": bootstrap_seed,
            "resampling_unit": "paired environment seed",
            "fast_probability_unique_highest": {
                metric: top_counts[metric]["unique_highest"] / bootstrap_samples
                for metric in METRICS
            },
            "fast_probability_tied_for_highest": {
                metric: top_counts[metric]["tied_for_highest"] / bootstrap_samples
                for metric in METRICS
            },
        },
        "by_mode": by_mode,
        "paired_fast_vs_mode": paired_fast_vs_mode,
        "cumulative_by_seed": cumulative,
        "interpretation": (
            "Exploratory paired analysis. Bootstrap intervals quantify seed "
            "variability; they do not establish equivalence or generalize to Jev."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=50_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260925)
    args = parser.parse_args()
    if args.bootstrap_samples <= 0:
        parser.error("bootstrap-samples must be positive")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    analysis = analyze(args.inputs, args.bootstrap_samples, args.bootstrap_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(analysis, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
