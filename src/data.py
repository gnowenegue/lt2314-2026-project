"""Load and preprocess the Contextual Abuse Dataset (CAD v1.1)."""

from collections.abc import Collection
from enum import StrEnum
from pathlib import Path

import pandas as pd

from src.config import CAD_PATH

ABUSIVE_LABELS = frozenset({
    "IdentityDirectedAbuse",
    "AffiliationDirectedAbuse",
    "PersonDirectedAbuse",
})


# Slur marks a non-hateful use of a slur, so it is not abuse
NON_ABUSIVE_LABELS = frozenset({
    "Neutral",
    "CounterSpeech",
    "Slur",
})


class ContextGroup(StrEnum):
    NO_PARENT = "no_parent"
    SINGLE_PARENT = "single_parent"
    MULTI_TURN = "multi_turn"
    MISSING_PARENT = "missing_parent"


def load_data(
    split: str = "dev",
    cad_path: Path | str = CAD_PATH,
) -> pd.DataFrame:
    """Load CAD data for a specific split, with one row per info_id."""

    full_df = _read_cad(cad_path)
    split_df = full_df[full_df["split"] == split]

    if split_df.empty:
        raise ValueError(f"No data found for split={split!r} in {cad_path}")

    # build parent links from the full dataset
    # so that replies can still resolve parent posts
    # that live in another split (e.g., exclude_empty)
    raw_parent_ids = _get_raw_parent_ids(full_df)
    parent_map = _build_parent_map(raw_parent_ids)
    ids_with_missing_parent = _find_ids_with_missing_parent(raw_parent_ids, parent_map)

    records = [
        _build_record(info_id, group, parent_map, ids_with_missing_parent)
        for info_id, group in split_df.groupby("info_id", sort=False)
    ]

    return pd.DataFrame(records)


def load_text_lookup(cad_path: Path | str = CAD_PATH) -> dict[str, str]:
    """Map every info_id in CAD (all splits) to its cleaned text.

    Used to read parent comments, which can live in another split.
    """

    full_df = _read_cad(cad_path)
    dedup_df = full_df.drop_duplicates(subset=["info_id"])

    text_lookup = {
        info_id: _clean_text(text)
        for info_id, text in zip(
            dedup_df["info_id"], dedup_df["meta_text"], strict=True
        )
    }

    # many posts have an empty body, so show their title instead
    for info_id, text in text_lookup.items():
        if info_id.endswith("-post") and not text.strip():
            title_id = info_id.removesuffix("-post") + "-title"
            text_lookup[info_id] = text_lookup.get(title_id, "")

    return text_lookup


def _read_cad(cad_path: Path | str) -> pd.DataFrame:
    """Read the raw CAD file."""

    # no strings will be parsed as NaN
    full_df = pd.read_csv(cad_path, sep="\t", keep_default_na=False)

    for column in ["info_id", "info_id.parent"]:
        full_df[column] = full_df[column].str.strip()

    return full_df


def _get_raw_parent_ids(full_df: pd.DataFrame) -> dict[str, str]:
    """Map each info_id to its raw info_id.parent value."""

    dedup_df = full_df.drop_duplicates(subset=["info_id"])

    return dict(zip(dedup_df["info_id"], dedup_df["info_id.parent"], strict=True))


def _build_parent_map(raw_parent_ids: dict[str, str]) -> dict[str, str | None]:
    """Map each info_id to its direct parent (None if top-level or missing)."""

    return {
        info_id: _resolve_parent_id(parent_id, raw_parent_ids.keys())
        for info_id, parent_id in raw_parent_ids.items()
    }


def _resolve_parent_id(parent_id: str, info_ids: Collection[str]) -> str | None:
    """Resolve a parent ID to its matching info_id, handling -post/-title suffixes.

    In CAD, a reply's info_id.parent stores the bare Reddit submission ID,
    while the submission row itself has "-post" or "-title" appended.
    """

    if _is_top_level(parent_id):
        return None

    if parent_id in info_ids:
        return parent_id

    # a submission has separate "-title" and "-post" rows with no link between
    # them, so depth is the same either way. we pick "-post" because it
    # holds the body text, and fall back to "-title" for title-only submissions
    if f"{parent_id}-post" in info_ids:
        return f"{parent_id}-post"

    if f"{parent_id}-title" in info_ids:
        return f"{parent_id}-title"

    return None


def _is_top_level(parent_id: str) -> bool:
    """Check if info_id.parent value is blank or "NA".

    If so, the comment is a top-level post and has no parent.
    """

    return parent_id in ("", "NA")


def _find_ids_with_missing_parent(
    raw_parent_ids: dict[str, str],
    parent_map: dict[str, str | None],
) -> set[str]:
    """Find comments whose parent is missing from the dataset."""

    return {
        info_id
        for info_id, parent_id in raw_parent_ids.items()
        if not _is_top_level(parent_id) and parent_map[info_id] is None
    }


def _build_record(
    info_id: str,
    group: pd.DataFrame,
    parent_map: dict[str, str | None],
    ids_with_missing_parent: set[str],
) -> dict[str, object]:
    """Aggregate all annotation rows for a single comment into one record.

    A comment is abusive if any of its labels is abusive, and needs context
    if any of its rows says so.
    """

    labels = sorted(set(group["annotation_Primary"]))

    is_abusive = any(label in ABUSIVE_LABELS for label in labels)
    needs_context = bool((group["annotation_Context"] == "PreviousContent").any())
    parent_chain = _build_parent_chain(info_id, parent_map)
    depth = len(parent_chain)

    has_missing_parent = _has_missing_parent_in_chain(
        info_id, parent_chain, ids_with_missing_parent
    )
    context_group = _get_context_group(depth, has_missing_parent)

    return {
        "info_id": info_id,
        "text": _clean_text(group["meta_text"].iloc[0]),
        "labels": ",".join(labels),
        "is_abusive": is_abusive,
        "needs_context": needs_context,
        "depth": depth,
        "context_group": context_group,
        "parent_chain": parent_chain,
    }


def _build_parent_chain(
    info_id: str,
    parent_map: dict[str, str | None],
) -> list[str]:
    """Build the chain from the top-level post down to the direct parent."""

    chain: list[str] = []
    parent = parent_map.get(info_id)

    # stop on self-links and loops so bad data cannot cause an endless loop
    while parent is not None and parent != info_id and parent not in chain:
        chain.append(parent)
        parent = parent_map.get(parent)

    return list(reversed(chain))


def _has_missing_parent_in_chain(
    info_id: str,
    parent_chain: list[str],
    ids_with_missing_parent: set[str],
) -> bool:
    """Check if the comment or any of its ancestors has a missing parent."""

    return any(
        comment_id in ids_with_missing_parent for comment_id in [info_id, *parent_chain]
    )


def _get_context_group(depth: int, has_missing_parent: bool) -> ContextGroup:
    """Classify a comment by how many parent turns exist above it."""

    # a broken link anywhere up the chain makes the depth unreliable
    if has_missing_parent:
        return ContextGroup.MISSING_PARENT

    if depth == 0:
        return ContextGroup.NO_PARENT

    if depth == 1:
        return ContextGroup.SINGLE_PARENT

    return ContextGroup.MULTI_TURN


def _clean_text(text: str) -> str:
    """Replace CAD's [linebreak] placeholder with a newline character."""

    return text.replace("[linebreak]", "\n")
