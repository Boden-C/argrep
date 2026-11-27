"""Summarize semantic graph audits and compare them with reference judgments."""

import argparse
import json
from statistics import mean
import sys

from common import read_by_id
from graphs import CHECKS, audit_graph


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def binary(expected, predicted):
    """Report agreement and positive-class classification metrics."""
    pairs = list(zip(expected, predicted, strict=True))
    n = len(pairs)
    tp = sum(gold and pred for gold, pred in pairs)
    fp = sum(not gold and pred for gold, pred in pairs)
    fn = sum(gold and not pred for gold, pred in pairs)
    tn = n - tp - fp - fn
    agreement = (tp + tn) / n
    chance = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n**2
    return {
        "n": n, "true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn,
        "precision": rate(tp, tp + fp), "recall": rate(tp, tp + fn),
        "f1": rate(2 * tp, 2 * tp + fp + fn), "specificity": rate(tn, tn + fp),
        "agreement": agreement, "kappa": rate(agreement - chance, 1 - chance),
    }


def summarize(audits, reference=None):
    """Score audits against optional unchanged, corrupted, or human-labeled graphs."""
    predicted = {}
    for essay_id, row in audits.items():
        result = audit_graph({"checks": row.get("checks"), "passed_all": row.get("passed_all")})
        predicted[essay_id] = {key for key, check in result["checks"].items() if not check["pass"]}
    n = len(predicted)
    failures = {key: sum(key in checks for checks in predicted.values()) for key in CHECKS}
    output = {
        "graphs": n, "passed_all": sum(not checks for checks in predicted.values()),
        "failures_by_check": failures, "mean_failed_checks": sum(failures.values()) / n,
    }
    if reference is None:
        return output
    if reference.keys() != audits.keys():
        raise ValueError("reference and audit IDs must match")
    expected = {}
    for essay_id, row in reference.items():
        checks = row.get("failed_checks")
        if not isinstance(checks, list) or any(not isinstance(key, str) or key not in CHECKS for key in checks):
            raise ValueError(f"{essay_id!r}: failed_checks must list known check names")
        if len(checks) != len(set(checks)):
            raise ValueError(f"{essay_id!r}: duplicate failed check")
        expected[essay_id] = set(checks)
    per_check = {
        key: binary((key in expected[i] for i in audits), (key in predicted[i] for i in audits))
        for key in CHECKS
    }
    f1 = [check["f1"] for check in per_check.values()]
    return {
        **output,
        "per_check": per_check,
        "macro_f1": mean(f1) if None not in f1 else None,
        "checklist": binary(
            (key in expected[i] for i in audits for key in CHECKS),
            (key in predicted[i] for i in audits for key in CHECKS),
        ),
        "any_issue": binary((bool(expected[i]) for i in audits), (bool(predicted[i]) for i in audits)),
        "exact_failed_check_match": sum(expected[i] == predicted[i] for i in audits),
        "all_reference_failures_flagged": sum(bool(expected[i]) and expected[i] <= predicted[i] for i in audits),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audits")
    parser.add_argument("output")
    parser.add_argument("--reference", help="JSONL with id and failed_checks for each candidate")
    args = parser.parse_args()
    audits = read_by_id(args.audits)
    reference = read_by_id(args.reference) if args.reference else None
    result = summarize(audits, reference)
    with open(args.output, "x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
