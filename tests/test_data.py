import pandas as pd
import pytest

from src.data import (
    ContextGroup,
    _build_parent_chain,
    _build_parent_map,
    _build_record,
    _find_ids_with_missing_parent,
    _get_context_group,
    _get_raw_parent_ids,
    _has_missing_parent_in_chain,
    _resolve_parent_id,
)


def test_build_parent_map() -> None:
    df = pd.DataFrame([
        {"info_id": "p1-post", "info_id.parent": "NA"},
        {"info_id": "c1", "info_id.parent": "p1"},
        {"info_id": "c1", "info_id.parent": "p1"},  # duplicate annotator row
        {"info_id": "c2", "info_id.parent": "c1"},
    ])

    assert _build_parent_map(_get_raw_parent_ids(df)) == {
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


def test_build_record() -> None:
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

    record = _build_record("c1", abusive_group, parent_map, set())
    assert record["info_id"] == "c1"
    assert record["text"] == "Reply\ntext"
    assert record["labels"] == "Neutral,PersonDirectedAbuse"
    assert record["is_abusive"] is True
    assert record["needs_context"] is True

    # the missing-parent set must reach the context group step
    missing_record = _build_record("c1", abusive_group, parent_map, {"c1"})
    assert missing_record["context_group"] == ContextGroup.MISSING_PARENT

    clean_group = pd.DataFrame([
        {
            "meta_text": "Root post",
            "annotation_Primary": "Neutral",
            "annotation_Context": "NotRelevant",
        }
    ])
    clean_record = _build_record("p1-post", clean_group, parent_map, set())
    assert clean_record["is_abusive"] is False
    assert clean_record["needs_context"] is False


def test_find_ids_with_missing_parent() -> None:
    df = pd.DataFrame([
        {"info_id": "p1-post", "info_id.parent": "NA"},
        {"info_id": "c1", "info_id.parent": "p1"},
        {"info_id": "orphan", "info_id.parent": "gone"},
    ])

    raw_parent_ids = _get_raw_parent_ids(df)
    parent_map = _build_parent_map(raw_parent_ids)

    assert _find_ids_with_missing_parent(raw_parent_ids, parent_map) == {"orphan"}


@pytest.mark.parametrize(
    ("info_id", "parent_chain", "expected"),
    [
        ("orphan", [], True),  # the comment itself has a missing parent
        ("grandchild", ["orphan"], True),  # only an ancestor is broken
        ("clean", ["post"], False),
    ],
)
def test_has_missing_parent_in_chain(
    info_id: str,
    parent_chain: list[str],
    expected: bool,
) -> None:
    assert _has_missing_parent_in_chain(info_id, parent_chain, {"orphan"}) == expected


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


@pytest.mark.parametrize(
    ("depth", "has_missing_parent", "expected"),
    [
        (0, False, ContextGroup.NO_PARENT),
        (1, False, ContextGroup.SINGLE_PARENT),
        (2, False, ContextGroup.MULTI_TURN),
        # missing parent wins over any depth
        (0, True, ContextGroup.MISSING_PARENT),
    ],
)
def test_get_context_group(
    depth: int,
    has_missing_parent: bool,
    expected: ContextGroup,
) -> None:
    assert _get_context_group(depth, has_missing_parent) == expected
