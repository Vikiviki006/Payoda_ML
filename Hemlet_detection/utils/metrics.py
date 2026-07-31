"""Metric computation helpers and evaluation result parsers."""

import numpy as np


def compute_f1_score(precision: float, recall: float) -> float:
    """Computes harmonic mean F1 Score from Precision and Recall.

    Args:
        precision: Calculated precision value.
        recall: Calculated recall value.

    Returns:
        float: Computed F1 Score.
    """
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def format_metrics_summary(results: dict) -> str:
    """Formats validation metrics dictionary into a readable summary string.

    Args:
        results: Dictionary containing metric scores.

    Returns:
        str: Formatted tabular text representation of metrics.
    """
    p = results.get("precision", 0.0)
    r = results.get("recall", 0.0)
    map50 = results.get("map50", 0.0)
    map50_95 = results.get("map50_95", 0.0)
    f1 = compute_f1_score(p, r)

    summary = (
        f"\n{'='*40}\n"
        f"        EVALUATION METRICS SUMMARY\n"
        f"{'='*40}\n"
        f"Precision  (P)    : {p:.4f}\n"
        f"Recall     (R)    : {r:.4f}\n"
        f"F1-Score   (F1)   : {f1:.4f}\n"
        f"mAP @ 0.50        : {map50:.4f}\n"
        f"mAP @ 0.50:0.95   : {map50_95:.4f}\n"
        f"{'='*40}\n"
    )
    return summary