"""Evaluation metrics, slice breakdowns, false-alarm rankings, error sampling."""

from collections import defaultdict
from typing import Literal

import pandas as pd
from sklearn.metrics import confusion_matrix

from src.data import ABUSIVE_LABELS, NON_ABUSIVE_LABELS
from src.hurtlex import HURTLEX_CATEGORY_NAMES, HurtLexLevel, filter_by_level

# default column names in the evaluation DataFrame
TARGET_COL = "is_abusive"
LABELS_COL = "labels"
MATCHES_COL = "hurtlex_matches"

# HurtLexEntry fields that false alarms can be ranked by
RankField = Literal["category", "lemma"]


def _safe_divide(numerator: float, denominator: float) -> float:
    """Return numerator / denominator, or 0.0 when denominator is zero."""

    return float(numerator / denominator) if denominator else 0.0


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, int | float]:
    """Compute binary classification metrics from true and predicted labels.

    Every value comes from the confusion matrix, so macro-F1 always averages
    over both classes, even on a slice where one class is missing.
    """

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[False, True],
    ).ravel()

    f1_abusive = _safe_divide(2 * tp, 2 * tp + fp + fn)
    f1_non_abusive = _safe_divide(2 * tn, 2 * tn + fp + fn)

    return {
        "total": len(y_true),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": _safe_divide(tp, tp + fp),
        "recall": _safe_divide(tp, tp + fn),
        "f1": f1_abusive,
        "macro_f1": (f1_abusive + f1_non_abusive) / 2,
        "fpr": _safe_divide(fp, tn + fp),
        "fnr": _safe_divide(fn, tp + fn),
    }


def evaluate_predictions(
    df: pd.DataFrame,
    pred_cols: list[str] | str,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Compare one or more prediction columns against the target column."""

    if isinstance(pred_cols, str):
        pred_cols = [pred_cols]

    rows = []
    for pred_col in pred_cols:
        metrics = compute_metrics(df[target_col], df[pred_col])
        rows.append({"pred_col": pred_col, **metrics})

    return pd.DataFrame(rows)


def evaluate_by_slice(
    df: pd.DataFrame,
    group_col: str,
    pred_col: str,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Compute binary metrics broken down by a dataset slice column."""

    rows = []
    for group_val, group_df in df.groupby(group_col, sort=False):
        metrics = compute_metrics(group_df[target_col], group_df[pred_col])
        rows.append({group_col: group_val, **metrics})

    return pd.DataFrame(rows)


def missed_abuse_by_label(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Break down recall and FNR across abusive CAD gold labels.

    A multi-label comment counts under each of its labels, so the totals can
    add up to more than the number of comments.
    """

    abusive_df = df[df[target_col]]
    counts = _count_by_label(abusive_df, ABUSIVE_LABELS, pred_col)

    rows = []
    for label, (total, tp) in counts.items():
        fn = total - tp
        rows.append({
            "label": label,
            "total": total,
            "tp": tp,
            "fn": fn,
            "recall": _safe_divide(tp, total),
            "fnr": _safe_divide(fn, total),
        })

    return pd.DataFrame(rows)


def false_alarms_by_label(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Break down FPR across non-abusive CAD gold labels.

    A multi-label comment counts under each of its labels, so the totals can
    add up to more than the number of comments.
    """

    non_abusive_df = df[~df[target_col]]
    counts = _count_by_label(non_abusive_df, NON_ABUSIVE_LABELS, pred_col)

    rows = []
    for label, (total, fp) in counts.items():
        rows.append({
            "label": label,
            "total": total,
            "fp": fp,
            "tn": total - fp,
            "fpr": _safe_divide(fp, total),
        })

    return pd.DataFrame(rows)


def _count_by_label(
    df: pd.DataFrame,
    labels: frozenset[str],
    pred_col: str,
) -> dict[str, tuple[int, int]]:
    """For each CAD label, count all comments and the ones predicted abusive.

    Returns {label: (total, predicted_abusive)}, sorted by label name.
    A comment with several labels is counted once under each of them
    (`data.load_data` already removes duplicate labels).
    """

    totals = {label: 0 for label in sorted(labels)}
    predicted = {label: 0 for label in sorted(labels)}

    for labels_str, pred in zip(df[LABELS_COL], df[pred_col], strict=True):
        for label in labels_str.split(","):
            if label not in totals:
                continue
            totals[label] += 1
            if pred:
                predicted[label] += 1

    return {label: (totals[label], predicted[label]) for label in totals}


def sample_errors(
    df: pd.DataFrame,
    pred_col: str,
    text_lookup: dict[str, str],
    n_per_type: int,
    random_seed: int,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Pick random missed abuse and false alarm comments to read by hand.

    `text_lookup` maps info_id to text and is used to fill in the direct parent.
    `failure_type` is left empty for your own notes.
    """

    error_groups = {
        "missed_abuse": df[df[target_col] & ~df[pred_col]],
        "false_alarm": df[~df[target_col] & df[pred_col]],
    }

    rows = []
    for error_type, error_df in error_groups.items():
        sample_size = min(n_per_type, len(error_df))
        sample_df = error_df.sample(sample_size, random_state=random_seed)

        for record in sample_df.to_dict("records"):
            parent_chain = record["parent_chain"]
            parent_text = text_lookup.get(parent_chain[-1], "") if parent_chain else ""
            matched_words = sorted({entry.lemma for entry in record[MATCHES_COL]})

            rows.append({
                "info_id": record["info_id"],
                "error_type": error_type,
                "text": record["text"],
                "parent_text": parent_text,
                "labels": record[LABELS_COL],
                "needs_context": record["needs_context"],
                "matched_words": ", ".join(matched_words),
                "failure_type": "",
            })

    return pd.DataFrame(rows)


# --- HurtLex false-alarm rankings ---


def false_alarms_by_category(
    df: pd.DataFrame,
    level: HurtLexLevel | str | None = None,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Rank HurtLex categories by how many false-alarm comments they trigger."""

    ranked = _rank_false_alarms(df, "category", level, target_col)

    descriptions = ranked["category"].map(HURTLEX_CATEGORY_NAMES).fillna("")
    ranked.insert(1, "description", descriptions)

    return ranked


def false_alarms_by_lemma(
    df: pd.DataFrame,
    level: HurtLexLevel | str | None = None,
    top_n: int | None = 20,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Rank HurtLex lemmas by how many false-alarm comments they trigger."""

    ranked = _rank_false_alarms(df, "lemma", level, target_col)

    lemma_categories = _categories_by_lemma(df[MATCHES_COL], level)
    ranked.insert(1, "categories", ranked["lemma"].map(lemma_categories).fillna(""))

    if top_n is None:
        return ranked
    return ranked.head(top_n)


def _rank_false_alarms(
    df: pd.DataFrame,
    field: RankField,
    level: HurtLexLevel | str | None,
    target_col: str,
) -> pd.DataFrame:
    """Build a table of HurtLex keys (categories or lemmas), most FPs first.

    `share_of_all_fp` can add up to more than 1 across rows, because one
    comment can match several keys.
    """

    tp_counts, fp_counts, total_fp = _count_matched_comments(
        df, field, level, target_col
    )

    rows = []
    for key in tp_counts.keys() | fp_counts.keys():
        tp = tp_counts[key]
        fp = fp_counts[key]
        rows.append({
            field: key,
            "triggered_comments": tp + fp,
            "tp_comments": tp,
            "fp_comments": fp,
            "precision": _safe_divide(tp, tp + fp),
            "share_of_all_fp": _safe_divide(fp, total_fp),
        })

    # pass the columns explicitly so an empty result still has them
    columns = [
        field,
        "triggered_comments",
        "tp_comments",
        "fp_comments",
        "precision",
        "share_of_all_fp",
    ]
    ranked = pd.DataFrame(rows, columns=columns)

    return ranked.sort_values(
        by=["fp_comments", "triggered_comments", field],
        ascending=[False, False, True],
        ignore_index=True,
    )


def _count_matched_comments(
    df: pd.DataFrame,
    field: RankField,
    level: HurtLexLevel | str | None,
    target_col: str,
) -> tuple[defaultdict[str, int], defaultdict[str, int], int]:
    """Count how many abusive (TP) and non-abusive (FP) comments each key matches.

    `field` is "category" or "lemma". A key is counted at most once per comment.
    Also returns the total number of FP comments (non-abusive with any match).
    """

    tp_counts: defaultdict[str, int] = defaultdict(int)
    fp_counts: defaultdict[str, int] = defaultdict(int)
    total_fp = 0

    for is_abusive, entries in zip(df[target_col], df[MATCHES_COL], strict=True):
        kept = filter_by_level(entries, level)
        if not kept:
            continue

        keys = {getattr(entry, field) for entry in kept}

        if is_abusive:
            for key in keys:
                tp_counts[key] += 1
        else:
            total_fp += 1
            for key in keys:
                fp_counts[key] += 1

    return tp_counts, fp_counts, total_fp


def _categories_by_lemma(
    entries_series: pd.Series,
    level: HurtLexLevel | str | None,
) -> dict[str, str]:
    """Map each matched lemma to its sorted, comma-separated HurtLex categories."""

    categories: defaultdict[str, set[str]] = defaultdict(set)

    for entries in entries_series:
        for entry in filter_by_level(entries, level):
            categories[entry.lemma].add(entry.category)

    return {lemma: ",".join(sorted(cats)) for lemma, cats in categories.items()}
