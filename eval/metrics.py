"""Classification metrics as plain JSON-serialisable dicts."""

from __future__ import annotations

from collections.abc import Sequence

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def classification_metrics(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> dict:
    """Accuracy, macro-F1 (over labels present in y_true), per-class scores, confusion matrix.

    Labels never seen in y_true are kept in the confusion matrix but excluded from macro-F1,
    so a class with zero test support cannot drag the score down.
    """
    y_true, y_pred = list(y_true), list(y_pred)
    extra = sorted((set(y_true) | set(y_pred)) - set(labels))
    all_labels = list(labels) + extra
    scored = [lab for lab in all_labels if lab in set(y_true)]

    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=scored, zero_division=0
    )
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=scored, average="macro", zero_division=0)
        ),
        "per_class": {
            lab: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i, lab in enumerate(scored)
        },
        "confusion": {
            "labels": all_labels,
            "matrix": confusion_matrix(y_true, y_pred, labels=all_labels).tolist(),
        },
    }
