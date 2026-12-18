"""Evaluation metrics and slice breakdowns."""

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def evaluate_predictions(
    df: pd.DataFrame,
    pred_cols: list[str] | str,
    target_col: str = "is_abusive",
) -> pd.DataFrame:
    """Compare one or more prediction columns against the target column."""

    cols = [pred_cols] if isinstance(pred_cols, str) else pred_cols
    rows = []

    for pred_col in cols:
        metrics = compute_metrics(df[target_col], df[pred_col])
        rows.append({"pred_col": pred_col, **metrics})

    return pd.DataFrame(rows)


def evaluate_by_slice(
    df: pd.DataFrame,
    group_col: str,
    pred_col: str,
    target_col: str = "is_abusive",
) -> pd.DataFrame:
    """Compute binary metrics broken down by a dataset slice column."""

    rows = []

    for group_val, group_df in df.groupby(group_col, sort=False):
        metrics = compute_metrics(group_df[target_col], group_df[pred_col])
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
