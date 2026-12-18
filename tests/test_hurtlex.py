import tempfile
import unittest
from pathlib import Path

from src.hurtlex import HurtLexEntry, HurtLexLevel, HurtLexMatcher

SAMPLE_LEXICON: dict[str, list[HurtLexEntry]] = {
    "ass": [
        HurtLexEntry("ass", "an", HurtLexLevel.INCLUSIVE, False),
        HurtLexEntry("ass", "asf", HurtLexLevel.INCLUSIVE, False),
    ],
    "moron": [HurtLexEntry("moron", "ddp", HurtLexLevel.CONSERVATIVE, True)],
    "bitch": [HurtLexEntry("bitch", "an", HurtLexLevel.CONSERVATIVE, False)],
    "fucking": [HurtLexEntry("fucking", "cds", HurtLexLevel.CONSERVATIVE, False)],
    "homophobic slur": [
        HurtLexEntry("homophobic slur", "om", HurtLexLevel.CONSERVATIVE, False)
    ],
    "ass-kisser": [
        HurtLexEntry("ass-kisser", "cds", HurtLexLevel.INCLUSIVE, False)
    ],
}


class TestHurtLexMatcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.matcher = HurtLexMatcher(SAMPLE_LEXICON)

    def test_match_text_and_match_texts(self) -> None:
        mixed = self.matcher.match_text("morons\nand homophobic slurs")
        self.assertEqual(
            mixed,
            [
                HurtLexEntry(
                    "homophobic slur",
                    "om",
                    HurtLexLevel.CONSERVATIVE,
                    False
                ),
                HurtLexEntry("moron", "ddp", HurtLexLevel.CONSERVATIVE, True),
            ],
        )

        batch = self.matcher.match_texts(["Have a nice day.", "What an ass."])
        self.assertEqual(
            batch,
            [
                [],
                [
                    HurtLexEntry("ass", "an", HurtLexLevel.INCLUSIVE, False),
                    HurtLexEntry("ass", "asf", HurtLexLevel.INCLUSIVE, False),
                ],
            ],
        )

    def test_load_lexicon_normalizes_and_deduplicates(self) -> None:
        tsv_content = (
            "id\tpos\tcategory\tstereotype\tlemma\tlevel\n"
            "EN1\tn\tsvp\tno\t Angry \tinclusive\n"
            "EN2\ta\tsvp\tno\tangry\tinclusive\n"
            "EN3\tn\tddp\tno\t   \tconservative\n"
            "EN4\tn\tdmc\tyes\tbarbarous\tconservative\n"
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            tsv_path = Path(tmp_dir) / "hurtlex_sample.tsv"
            tsv_path.write_text(tsv_content, encoding="utf-8")

            lexicon = HurtLexMatcher._load_lexicon(tsv_path)

        self.assertEqual(
            lexicon,
            {
                "angry": [HurtLexEntry("angry", "svp", HurtLexLevel.INCLUSIVE, False)],
                "barbarous": [
                    HurtLexEntry(
                        "barbarous",
                        "dmc",
                        HurtLexLevel.CONSERVATIVE,
                        True
                    )
                ],
            },
        )

    def test_build_phrase_regex_pattern(self) -> None:
        single_only = {"moron": [HurtLexEntry(
            "moron", "ddp", HurtLexLevel.CONSERVATIVE, True)]}
        self.assertIsNone(
            HurtLexMatcher._build_phrase_regex_pattern(single_only))

        pattern = self.matcher.phrase_regex_pattern
        self.assertIsNotNone(pattern)
        assert pattern is not None
        self.assertIsNone(pattern.search("superass-kissers"))

    def test_find_token_matches(self) -> None:
        # "class" must NOT trigger substring match on "ass"
        clean_doc = self.matcher.nlp_model("The class starts at noon.")
        matched = self.matcher._find_token_matches(clean_doc)
        self.assertNotIn("ass", matched)

        # Plurals match via lemmatization; exact inflected forms match via raw form
        doc = self.matcher.nlp_model(
            "Those morons and bitches are fucking wrong.")
        matched = self.matcher._find_token_matches(doc)
        self.assertEqual(matched, {"moron", "bitch", "fucking"})

    def test_find_phrase_matches(self) -> None:
        text = "Stop using Homophobic Slurs and ass-kisser here."
        doc = self.matcher.nlp_model(text)
        matched = self.matcher._find_phrase_matches(text, doc)
        self.assertEqual(matched, {"homophobic slur", "ass-kisser"})

        # Punctuation keeps tokens separated across sentence boundaries
        boundary_text = "Not homophobic. Slurs are bad."
        boundary_doc = self.matcher.nlp_model(boundary_text)
        self.assertEqual(self.matcher._find_phrase_matches(
            boundary_text, boundary_doc), set())


if __name__ == "__main__":
    unittest.main()
