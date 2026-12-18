"""Evaluation metrics and slice breakdowns."""

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def evaluate_predictions(
    df: pd.DataFrame,
    pred_cols: dict[str, str],
) -> pd.DataFrame:
    """Compare multiple prediction columns side by side against is_abusive."""

    rows = []

    for mode, pred_col in pred_cols.items():
        metrics = compute_metrics(df["is_abusive"], df[pred_col])
        rows.append({"mode": mode, **metrics})

    return pd.DataFrame(rows)


def evaluate_by_slice(
    df: pd.DataFrame,
    group_col: str,
    pred_col: str,
) -> pd.DataFrame:
    """Compute binary metrics broken down by a dataset slice column."""

    rows = []

    for group_val, group_df in df.groupby(group_col, sort=False):
        metrics = compute_metrics(group_df["is_abusive"], group_df[pred_col])
        rows.append({group_col: group_val, **metrics})

    return pd.DataFrame(rows)


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, int | float]:
    """Compute all the necessary metrics."""

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[False, True]
    ).ravel()

    precision, recall, f1_score, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0
    )

    _, _, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    all_negatives = tn + fp
    all_positives = tp + fn

    fpr = fp / all_negatives if all_negatives else 0.0
    fnr = fn / all_positives if all_positives else 0.0

    return {
        "total": int(len(y_true)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1_score),
        "macro_f1": float(macro_f1),
        "fpr": float(fpr),
        "fnr": float(fnr),
    }
