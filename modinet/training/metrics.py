"""Unweighted F1 (UF1) and unweighted average recall (UAR).

Predictions are pooled across folds and seeds and scored once, so the metrics
reflect the full evaluation set rather than an average of per-fold values.
"""

from __future__ import annotations

from typing import Sequence

from sklearn.metrics import f1_score, recall_score


def unweighted_scores(
    y_true: Sequence[int], y_pred: Sequence[int], n_classes: int
) -> tuple[float, float]:
    """Return ``(uf1, uar)``: macro-averaged F1 and recall over all classes."""
    labels = list(range(n_classes))
    uf1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    uar = recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return float(uf1), float(uar)
