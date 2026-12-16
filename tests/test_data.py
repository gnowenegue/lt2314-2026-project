"""Unit tests for CAD data loading and preprocessing (src/data.py)."""

import unittest

import pandas as pd

from src.data import (
    ContextGroup,
    _build_parent_chain,
    _build_parent_map,
    _clean_text,
    _get_context_group,
    _resolve_parent_id,
    _tabulate_data,
)


class TestDataHelpers(unittest.TestCase):
    def test_resolve_parent_id(self) -> None:
        info_ids = {"c1", "p1-post", "t1-title"}

        self.assertIsNone(_resolve_parent_id("", info_ids))
        self.assertIsNone(_resolve_parent_id("NA", info_ids))
        self.assertIsNone(_resolve_parent_id("missing", info_ids))
        self.assertEqual(_resolve_parent_id("c1", info_ids), "c1")
        self.assertEqual(_resolve_parent_id("p1", info_ids), "p1-post")
        self.assertEqual(_resolve_parent_id("t1", info_ids), "t1-title")

    def test_build_parent_map(self) -> None:
        df = pd.DataFrame([
            {"info_id": "p1-post", "info_id.parent": "NA"},
            {"info_id": "c1", "info_id.parent": "p1"},
            {"info_id": "c1", "info_id.parent": "p1"},  # duplicate annotator row
            {"info_id": "c2", "info_id.parent": "c1"},
        ])

        self.assertEqual(
            _build_parent_map(df),
            {"p1-post": None, "c1": "p1-post", "c2": "c1"},
        )

    def test_build_parent_chain(self) -> None:
        parent_map = {
            "p1-post": None,
            "c1": "p1-post",
            "c2": "c1",
            "self_loop": "self_loop",
            "cyc_a": "cyc_b",
            "cyc_b": "cyc_a",
        }

        self.assertEqual(_build_parent_chain("p1-post", parent_map), [])
        self.assertEqual(_build_parent_chain("c1", parent_map), ["p1-post"])
        self.assertEqual(
            _build_parent_chain("c2", parent_map), ["p1-post", "c1"]
        )
        self.assertEqual(_build_parent_chain("self_loop", parent_map), [])
        self.assertEqual(_build_parent_chain("cyc_a", parent_map), ["cyc_b"])

    def test_clean_text(self) -> None:
        self.assertEqual(_clean_text("hello[linebreak]world"), "hello\nworld")

    def test_get_context_group(self) -> None:
        self.assertEqual(_get_context_group(0), ContextGroup.NO_PARENT)
        self.assertEqual(_get_context_group(1), ContextGroup.SINGLE_PARENT)
        self.assertEqual(_get_context_group(2), ContextGroup.MULTI_TURN)
        self.assertEqual(_get_context_group(5), ContextGroup.MULTI_TURN)
        with self.assertRaises(ValueError):
            _get_context_group(-1)

    def test_tabulate_data(self) -> None:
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
        self.assertEqual(record["info_id"], "c1")
        self.assertEqual(record["text"], "Reply\ntext")
        self.assertEqual(record["labels"], "Neutral,PersonDirectedAbuse")
        self.assertTrue(record["is_abusive"])
        self.assertTrue(record["needs_context"])
        self.assertEqual(record["depth"], 1)
        self.assertEqual(record["context_group"], ContextGroup.SINGLE_PARENT)
        self.assertEqual(record["parent_chain"], ["p1-post"])

        clean_group = pd.DataFrame([
            {
                "meta_text": "Root post",
                "annotation_Primary": "Neutral",
                "annotation_Context": "NotRelevant",
            }
        ])
        clean_record = _tabulate_data("p1-post", clean_group, parent_map)
        self.assertFalse(clean_record["is_abusive"])
        self.assertFalse(clean_record["needs_context"])
        self.assertEqual(clean_record["depth"], 0)
        self.assertEqual(clean_record["context_group"], ContextGroup.NO_PARENT)


if __name__ == "__main__":
    unittest.main()
