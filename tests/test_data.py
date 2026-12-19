import pandas as pd
import pytest

from src.data import (
    ContextGroup,
    _build_parent_chain,
    _build_parent_map,
    _clean_text,
    _get_context_group,
    _resolve_parent_id,
    _tabulate_data,
)


def test_build_parent_map() -> None:
    df = pd.DataFrame([
        {"info_id": "p1-post", "info_id.parent": "NA"},
        {"info_id": "c1", "info_id.parent": "p1"},
        {"info_id": "c1", "info_id.parent": "p1"},  # duplicate annotator row
        {"info_id": "c2", "info_id.parent": "c1"},
    ])

    assert _build_parent_map(df) == {
        "p1-post": None,
        "c1": "p1-post",
        "c2": "c1",
    }


@pytest.mark.parametrize(
    ("parent_id", "expected"),
    [
        ("", None),
        ("NA", None),
        ("missing", None),
        ("c1", "c1"),
        ("p1", "p1-post"),
        ("t1", "t1-title"),
    ],
)
def test_resolve_parent_id(parent_id: str, expected: str | None) -> None:
    info_ids = {"c1", "p1-post", "t1-title"}

    assert _resolve_parent_id(parent_id, info_ids) == expected


def test_tabulate_data() -> None:
    parent_map = {"p1-post": None, "c1": "p1-post"}
    abusive_group = pd.DataFrame([
        {
            "meta_text": "Reply[linebreak]text",
            "annotation_Primary": "Neutral",
            "annotation_Context": "NotRelevant",
        },
        {
            "meta_text": "Reply[linebreak]text",
            "annotation_Primary": "PersonDirectedAbuse",
            "annotation_Context": "PreviousContent",
        },
    ])

    record = _tabulate_data("c1", abusive_group, parent_map)
    assert record["info_id"] == "c1"
    assert record["text"] == "Reply\ntext"
    assert record["labels"] == "Neutral,PersonDirectedAbuse"
    assert record["is_abusive"] is True
    assert record["needs_context"] is True
    assert record["depth"] == 1
    assert record["context_group"] == ContextGroup.SINGLE_PARENT
    assert record["parent_chain"] == ["p1-post"]

    clean_group = pd.DataFrame([
        {
            "meta_text": "Root post",
            "annotation_Primary": "Neutral",
            "annotation_Context": "NotRelevant",
        }
    ])
    clean_record = _tabulate_data("p1-post", clean_group, parent_map)
    assert clean_record["is_abusive"] is False
    assert clean_record["needs_context"] is False
    assert clean_record["depth"] == 0
    assert clean_record["context_group"] == ContextGroup.NO_PARENT


@pytest.mark.parametrize(
    ("info_id", "expected"),
    [
        ("p1-post", []),
        ("c1", ["p1-post"]),
        ("c2", ["p1-post", "c1"]),
        ("self_loop", []),
        ("cyc_a", ["cyc_b"]),
    ],
)
def test_build_parent_chain(info_id: str, expected: list[str]) -> None:
    parent_map = {
        "p1-post": None,
        "c1": "p1-post",
        "c2": "c1",
        "self_loop": "self_loop",
        "cyc_a": "cyc_b",
        "cyc_b": "cyc_a",
    }

    assert _build_parent_chain(info_id, parent_map) == expected


def test_clean_text() -> None:
    assert _clean_text("hello[linebreak]world") == "hello\nworld"


@pytest.mark.parametrize(
    ("depth", "expected"),
    [
        (0, ContextGroup.NO_PARENT),
        (1, ContextGroup.SINGLE_PARENT),
        (2, ContextGroup.MULTI_TURN),
        (5, ContextGroup.MULTI_TURN),
    ],
)
def test_get_context_group(depth: int, expected: ContextGroup) -> None:
    assert _get_context_group(depth) == expected


def test_get_context_group_negative_depth_raises() -> None:
    with pytest.raises(ValueError):
        _get_context_group(-1)
