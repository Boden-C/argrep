"""Compute QWK and paired prompt-level comparisons."""

import argparse
from collections import defaultdict
import json
from statistics import mean, stdev
import sys

from scipy.stats import ttest_rel

from common import read_by_id, read_essays, read_jsonl
from score import INPUT_NAMES, LABELS, TRAITS, score_label


PRIMARY = ("thesis_clarity", "persuasiveness", "development")
AGGREGATIONS = ("pooled_qwk", "macro_prompt_qwk", "weighted_prompt_qwk")


def qwk(rows):
    """Compute quadratic weighted kappa on fixed ordinal label indices."""
    count = len(rows)
    observed = sum((gold - score) ** 2 for gold, score in rows) / count
    # Expected squared disagreement assumes independent gold and predicted labels.
    expected = (
        sum(gold**2 + score**2 for gold, score in rows) / count
        - 2 * sum(gold for gold, _ in rows) * sum(score for _, score in rows) / count**2
    )
    return 1 - observed / expected if expected > 0 else None


def metrics(cell):
    """Summarize overall and within-prompt agreement."""
    groups = defaultdict(list)
    for prompt_id, gold, score in cell.values():
        groups[prompt_id].append((gold, score))
    prompts = {prompt: qwk(groups[prompt]) for prompt in sorted(groups)}
    sizes = {prompt: len(groups[prompt]) for prompt in prompts}
    defined = None not in prompts.values()
    return {
        "n_essays": len(cell),
        "pooled_qwk": qwk([pair for group in groups.values() for pair in group]),
        "macro_prompt_qwk": mean(prompts.values()) if defined else None,
        "weighted_prompt_qwk": sum(value * sizes[prompt] for prompt, value in prompts.items()) / len(cell) if defined else None,
        "prompt_qwk": prompts,
        "prompt_sizes": sizes,
    }


def paired(candidate, baseline):
    """Compare QWK on matched prompts with the two-sided paired t-test."""
    candidate = candidate["prompt_qwk"]
    baseline = baseline["prompt_qwk"]
    prompts = sorted(baseline)
    result = dict(n_prompts=len(prompts), df=len(prompts) - 1, mean_difference=None,
                  paired_sd=None, statistic=None, p_value=None)
    missing = [prompt for prompt in prompts if None in (baseline[prompt], candidate[prompt])]
    if missing:
        return {**result, "reason": f"undefined QWK for prompts: {', '.join(missing)}"}
    left = [candidate[prompt] for prompt in prompts]
    right = [baseline[prompt] for prompt in prompts]
    differences = [a - b for a, b in zip(left, right)]
    result["mean_difference"] = mean(differences)
    if len(prompts) < 2:
        return {**result, "reason": "paired t-test requires two or more prompts"}
    result["paired_sd"] = stdev(differences)
    if result["paired_sd"] == 0:
        return {**result, "reason": "the paired differences have zero variance"}
    test = ttest_rel(left, right, alternative="two-sided")
    return {**result, "statistic": float(test.statistic), "p_value": float(test.pvalue)}


def holm(p_values):
    """Adjust the prespecified three-trait family of p-values."""
    adjusted = {}
    running_max = 0.0
    for rank, (trait, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        running_max = max(running_max, min(1.0, (len(p_values) - rank) * p))
        adjusted[trait] = running_max
    return adjusted


def evaluate(records, targets=None, essays=None, paper=False):
    """Validate prediction cells and return metrics grouped by model."""
    labels = {float(label): index for index, label in enumerate(LABELS)}
    cells = defaultdict(lambda: defaultdict(dict))
    prompts = {}
    gold_scores = {}
    demonstrations = {}
    for number, row in enumerate(records, 1):
        model, condition, trait, essay_id, prompt_id = (
            row.get(key) for key in ("model", "condition", "trait", "id", "prompt_id")
        )
        if not all(isinstance(key, str) and key.strip() for key in (model, condition, trait, essay_id, prompt_id)):
            raise ValueError(f"row {number}: missing or invalid model, condition, trait, id or prompt_id")
        if condition not in INPUT_NAMES or trait not in TRAITS:
            raise ValueError(f"row {number}: unknown condition or trait")
        gold, score = row.get("gold"), row.get("score")
        if any(type(value) not in (int, float) or value not in labels for value in (gold, score)):
            raise ValueError(f"row {number}: gold and score must use the seven half-point labels")
        if essays is not None:
            essay = essays.get(essay_id)
            if not essay or prompt_id != essay["prompt_id"] or gold != float(score_label(essay["scores"].get(trait))):
                raise ValueError(f"row {number}: {essay_id!r}/{trait} does not match the source essay or gold score")
        if prompts.setdefault(essay_id, prompt_id) != prompt_id or gold_scores.setdefault((essay_id, trait), gold) != gold:
            raise ValueError(f"row {number}: inconsistent gold metadata for {essay_id!r}")
        recorded = row.get("demos")
        if recorded is not None:
            if not isinstance(recorded, list) or any(not isinstance(demo, str) for demo in recorded):
                raise ValueError(f"row {number}: invalid demonstration IDs")
            if demonstrations.setdefault((model, essay_id), recorded) != recorded:
                raise ValueError(f"row {number}: demonstration order varies within {model}/{essay_id}")
            if isinstance(targets, dict) and "demos" in targets.get(essay_id, {}) and targets[essay_id]["demos"] != recorded:
                raise ValueError(f"row {number}: demonstrations differ from the supplied retrieval for {essay_id!r}")
        cell = cells[model][condition, trait]
        if essay_id in cell:
            raise ValueError(f"row {number}: duplicate prediction for {model}/{condition}/{trait}/{essay_id}")
        cell[essay_id] = (prompt_id, labels[gold], labels[score])
    if not cells:
        raise ValueError("no predictions")
    return {model: summarize(model, model_cells, targets, paper) for model, model_cells in sorted(cells.items())}


def summarize(model, cells, targets, paper=False):
    """Report descriptive deltas, paper tests, and the primary Holm correction."""
    conditions = [condition for condition in INPUT_NAMES if any(c == condition for c, _ in cells)]
    traits = [trait for trait in TRAITS if any(t == trait for _, t in cells)]
    expected_ids = set(targets) if targets is not None else next(iter(cells.values())).keys()
    if paper:
        if set(conditions) != set(INPUT_NAMES) or set(traits) != set(TRAITS):
            raise ValueError(f"{model}: paper evaluation requires all four conditions and 11 traits")
        if len({prompt for cell in cells.values() for prompt, _, _ in cell.values()}) != 10:
            raise ValueError(f"{model}: paper evaluation requires 10 held-out prompts")
    agreement = {}
    for condition in conditions:
        agreement[condition] = {}
        for trait in traits:
            cell = cells.get((condition, trait), {})
            if cell.keys() != expected_ids:
                raise ValueError(f"{model}/{condition}/{trait}: predictions do not match the target set")
            agreement[condition][trait] = metrics(cell)

    comparisons = {}
    for candidate, baseline in (
        ("list", "essay"), ("exact", "essay"), ("normalized", "essay"),
        ("normalized", "list"), ("normalized", "exact"),
    ):
        if candidate not in agreement or baseline not in agreement:
            continue
        results = {}
        for trait in traits:
            left, right = agreement[candidate][trait], agreement[baseline][trait]
            row = {}
            for key in AGGREGATIONS:
                row[f"{key}_delta"] = left[key] - right[key] if None not in (left[key], right[key]) else None
            if baseline == "essay" and candidate in ("exact", "normalized"):
                row["paired_t_test"] = paired(left, right)
            results[trait] = row
        comparisons[f"{candidate}_vs_{baseline}"] = results

    primary = comparisons.get("normalized_vs_essay", {})
    p_values = {trait: primary.get(trait, {}).get("paired_t_test", {}).get("p_value") for trait in PRIMARY}
    return {
        "conditions": agreement,
        "comparisons": comparisons,
        "holm_normalized_vs_essay": holm(p_values) if None not in p_values.values() else None,
    }


def main():
    """Evaluate one or more prediction files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+")
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--targets", help="JSONL defining the expected target IDs")
    parser.add_argument("--essays", help="Check prediction prompt IDs and gold labels against source essays")
    parser.add_argument("--paper", action="store_true", help="Require 10 prompts, four conditions and 11 traits per model")
    args = parser.parse_args()
    if args.paper and not (args.targets and args.essays):
        parser.error("--paper requires --targets and --essays")
    targets = read_by_id(args.targets) if args.targets else None
    essays = read_essays(args.essays) if args.essays else None
    if args.paper:
        for essay_id, row in targets.items():
            if "demos" not in row:
                continue
            demos = row["demos"]
            if (essay_id not in essays or not isinstance(demos, list) or len(demos) != 5
                    or any(not isinstance(demo, str) or demo not in essays for demo in demos)
                    or len(set(demos)) != 5
                    or any(essays[demo]["prompt_id"] == essays[essay_id]["prompt_id"] for demo in demos)):
                parser.error(f"{essay_id!r}: paper retrieval requires five distinct cross-prompt demonstrations")
    records = (row for path in args.predictions for row in read_jsonl(path))
    result = evaluate(records, targets, essays, args.paper)
    with open(args.output, "x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
