"""Load and preprocess the Contextual Abuse Dataset (CAD v1.1)."""

from enum import StrEnum
from pathlib import Path

import pandas as pd

from src.config import CAD_PATH

ABUSIVE_LABELS = frozenset({
    "IdentityDirectedAbuse",
    "AffiliationDirectedAbuse",
    "PersonDirectedAbuse",
})

NON_ABUSIVE_LABELS = frozenset({
    "Neutral",
    "CounterSpeech",
    "Slur",
})


class ContextGroup(StrEnum):
    NO_PARENT = "no_parent"
    SINGLE_PARENT = "single_parent"
    MULTI_TURN = "multi_turn"


def load_data(
    split: str = "dev",
    file_path: Path | str = CAD_PATH,
) -> pd.DataFrame:
    """Load and preprocess the dataset."""

    full_df = pd.read_csv(file_path, sep="\t", keep_default_na=False)
    split_df = full_df[full_df["split"] == split]

    if split_df.empty:
        raise ValueError(f"No rows found for split={split!r} in {file_path}")

    # build parent links from the full dataset
    # so that replies can still resolve parent posts
    # that live in another split (e.g., exclude_empty)
    parent_map = _build_parent_map(full_df)
    records = [
        _tabulate_data(info_id, group, parent_map)
        for info_id, group in split_df.groupby("info_id", sort=False)
    ]
    return pd.DataFrame(records)


def _build_parent_map(full_df: pd.DataFrame) -> dict[str, str | None]:
    """Build a map with each info_id to its direct parent info_id (or None if top-level)."""

    info_ids = set(full_df["info_id"])
    dedup_df = full_df.drop_duplicates(subset=["info_id"])

    return {
        info_id: _resolve_parent_id(parent_id, info_ids)
        for info_id, parent_id in zip(
            dedup_df["info_id"],
            dedup_df["info_id.parent"],
            strict=True
        )
    }


def _resolve_parent_id(parent_id: str, info_ids: set[str]) -> str | None:
    """Resolve a parent ID to its matching info_id, handling -post/-title suffixes.

    In CAD, a reply's info_id.parent stores the bare Reddit submission ID,
    while the submission row itself has "-post" or "-title" appended.
    """

    parent_id = parent_id.strip()

    if not parent_id or parent_id == "NA":
        return None

    if parent_id in info_ids:
        return parent_id

    if f"{parent_id}-post" in info_ids:
        return f"{parent_id}-post"

    if f"{parent_id}-title" in info_ids:
        return f"{parent_id}-title"

    return None


def _tabulate_data(
    info_id: str,
    group: pd.DataFrame,
    parent_map: dict[str, str | None],
) -> dict[str, object]:
    """Aggregate all annotator rows for a single comment into one record."""

    labels = sorted(set(group["annotation_Primary"]))
    is_abusive = any(label in ABUSIVE_LABELS for label in labels)
    needs_context = (group["annotation_Context"] == "PreviousContent").any()
    parent_chain = _build_parent_chain(info_id, parent_map)
    depth = len(parent_chain)

    return {
        "info_id": info_id,
        "text": _clean_text(group["meta_text"].iloc[0]),
        "labels": ",".join(labels),
        "is_abusive": bool(is_abusive),
        "needs_context": bool(needs_context),
        "depth": depth,
        "context_group": _get_context_group(depth),
        "parent_chain": parent_chain,
    }


def _build_parent_chain(
    info_id: str,
    parent_map: dict[str, str | None],
) -> list[str]:
    """Build the chain from the top-level post down to the direct parent."""

    chain: list[str] = []
    parent = parent_map.get(info_id)

    while parent is not None and parent != info_id and parent not in chain:
        chain.append(parent)
        parent = parent_map.get(parent)

    return list(reversed(chain))


def _clean_text(text: str) -> str:
    """Replace CAD's [linebreak] placeholder with a newline character."""

    return text.replace("[linebreak]", "\n")


def _get_context_group(depth: int) -> ContextGroup:
    """Classify a comment by how many parent turns exist above it."""

    if depth < 0:
        raise ValueError(f"depth must be non-negative, got {depth}")

    if depth == 0:
        return ContextGroup.NO_PARENT

    if depth == 1:
        return ContextGroup.SINGLE_PARENT

    return ContextGroup.MULTI_TURN
