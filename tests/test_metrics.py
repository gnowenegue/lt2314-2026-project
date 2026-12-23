import pandas as pd
import pytest

from src.hurtlex import HurtLexEntry, HurtLexLevel
from src.metrics import (
    _count_by_label,
    _rank_false_alarms,
    compute_metrics,
    false_alarms_by_category,
    sample_errors,
)


def _entry(lemma: str, category: str) -> HurtLexEntry:
    return HurtLexEntry(lemma, category, HurtLexLevel.CONSERVATIVE, stereotype=False)


def test_compute_metrics() -> None:
    # tp=2, fn=1, fp=1, tn=4
    y_true = pd.Series([True, True, True, False, False, False, False, False])
    y_pred = pd.Series([True, True, False, True, False, False, False, False])

    metrics = compute_metrics(y_true, y_pred)

    assert (metrics["tp"], metrics["fn"], metrics["fp"], metrics["tn"]) == (2, 1, 1, 4)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(2 / 3)
    # f1 for the non-abusive class is 2*4 / (2*4 + 1 + 1) = 0.8
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert metrics["fpr"] == pytest.approx(1 / 5)
    assert metrics["fnr"] == pytest.approx(1 / 3)


def test_compute_metrics_single_class_slice() -> None:
    # no abusive comments: the abusive-class f1 is 0, so macro-F1 is 0.5
    y_true = pd.Series([False, False])
    y_pred = pd.Series([False, False])

    metrics = compute_metrics(y_true, y_pred)

    assert metrics["f1"] == 0.0
    assert metrics["macro_f1"] == 0.5
    assert metrics["fpr"] == 0.0


def test_count_by_label() -> None:
    df = pd.DataFrame({
        "labels": ["CounterSpeech,PersonDirectedAbuse", "PersonDirectedAbuse"],
        "pred": [True, False],
    })

    counts = _count_by_label(df, frozenset({"PersonDirectedAbuse", "Slur"}), "pred")

    # CounterSpeech is not in the label set, so it is skipped
    assert counts == {"PersonDirectedAbuse": (2, 1), "Slur": (0, 0)}


def test_false_alarms_by_category() -> None:
    df = pd.DataFrame({
        "is_abusive": [True, False, False],
        "hurtlex_matches": [
            [_entry("pig", "an")],
            [_entry("pig", "an"), _entry("cow", "an")],  # "an" counted once
            [_entry("idiot", "om")],
        ],
    })

    ranked = false_alarms_by_category(df)

    assert ranked["category"].tolist() == ["an", "om"]
    assert ranked["tp_comments"].tolist() == [1, 0]
    assert ranked["fp_comments"].tolist() == [1, 1]
    assert ranked["share_of_all_fp"].tolist() == [0.5, 0.5]


def test_rank_false_alarms_empty_keeps_columns() -> None:
    df = pd.DataFrame({"is_abusive": [False], "hurtlex_matches": [[]]})

    ranked = _rank_false_alarms(df, "lemma", None, "is_abusive")

    assert ranked.empty
    assert "fp_comments" in ranked.columns


def test_sample_errors() -> None:
    # one of each: correct hit, missed abuse, false alarm, correct pass
    df = pd.DataFrame({
        "info_id": ["a", "b", "c", "d"],
        "text": ["hit", "missed", "alarm", "pass"],
        "labels": ["PersonDirectedAbuse"] * 2 + ["Neutral"] * 2,
        "is_abusive": [True, True, False, False],
        "needs_context": [False, True, False, False],
        "parent_chain": [[], ["root", "a"], [], []],
        "hurtlex_matches": [[_entry("pig", "an")], [], [_entry("cow", "an")], []],
        "pred": [True, False, True, False],
    })

    sample = sample_errors(df, "pred", {"a": "parent"}, n_per_type=5, random_seed=13)

    assert sample["info_id"].tolist() == ["b", "c"]
    assert sample["error_type"].tolist() == ["missed_abuse", "false_alarm"]
    # only the direct parent is shown, and top-level comments have none
    assert sample["parent_text"].tolist() == ["parent", ""]
    assert sample["matched_words"].tolist() == ["", "cow"]
