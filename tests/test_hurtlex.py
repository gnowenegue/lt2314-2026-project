from pathlib import Path

import pytest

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


@pytest.fixture(scope="module")
def matcher() -> HurtLexMatcher:
    return HurtLexMatcher(SAMPLE_LEXICON)


def test_match_text(matcher: HurtLexMatcher) -> None:
    mixed = matcher.match_text("morons\nand homophobic slurs")
    assert mixed == [
        HurtLexEntry("homophobic slur", "om", HurtLexLevel.CONSERVATIVE, False),
        HurtLexEntry("moron", "ddp", HurtLexLevel.CONSERVATIVE, True),
    ]


def test_match_texts(matcher: HurtLexMatcher) -> None:
    batch = matcher.match_texts(["Have a nice day.", "What an ass."])
    assert batch == [
        [],
        [
            HurtLexEntry("ass", "an", HurtLexLevel.INCLUSIVE, False),
            HurtLexEntry("ass", "asf", HurtLexLevel.INCLUSIVE, False),
        ],
    ]


def test_load_lexicon_normalizes_and_deduplicates(tmp_path: Path) -> None:
    tsv_content = (
        "id\tpos\tcategory\tstereotype\tlemma\tlevel\n"
        "EN1\tn\tsvp\tno\t Angry \tinclusive\n"
        "EN2\ta\tsvp\tno\tangry\tinclusive\n"
        "EN3\tn\tddp\tno\t   \tconservative\n"
        "EN4\tn\tdmc\tyes\tbarbarous\tconservative\n"
    )
    tsv_path = tmp_path / "hurtlex_sample.tsv"
    tsv_path.write_text(tsv_content, encoding="utf-8")

    lexicon = HurtLexMatcher._load_lexicon(tsv_path)

    assert lexicon == {
        "angry": [HurtLexEntry("angry", "svp", HurtLexLevel.INCLUSIVE, False)],
        "barbarous": [
            HurtLexEntry("barbarous", "dmc", HurtLexLevel.CONSERVATIVE, True)
        ],
    }


def test_build_phrase_regex_pattern(matcher: HurtLexMatcher) -> None:
    single_only = {
        "moron": [HurtLexEntry("moron", "ddp", HurtLexLevel.CONSERVATIVE, True)]
    }
    assert HurtLexMatcher._build_phrase_regex_pattern(single_only) is None

    pattern = matcher.phrase_regex_pattern
    assert pattern is not None
    assert pattern.search("superass-kissers") is None


def test_find_token_matches(matcher: HurtLexMatcher) -> None:
    # "class" must NOT trigger substring match on "ass"
    clean_doc = matcher.nlp_model("The class starts at noon.")
    matched = matcher._find_token_matches(clean_doc)
    assert "ass" not in matched

    # Plurals match via lemmatization; exact inflected forms match via raw form
    doc = matcher.nlp_model("Those morons and bitches are fucking wrong.")
    matched = matcher._find_token_matches(doc)
    assert matched == {"moron", "bitch", "fucking"}


def test_find_phrase_matches(matcher: HurtLexMatcher) -> None:
    text = "Stop using Homophobic Slurs and ass-kisser here."
    doc = matcher.nlp_model(text)
    matched = matcher._find_phrase_matches(text, doc)
    assert matched == {"homophobic slur", "ass-kisser"}

    # Punctuation keeps tokens separated across sentence boundaries
    boundary_text = "Not homophobic. Slurs are bad."
    boundary_doc = matcher.nlp_model(boundary_text)
    assert matcher._find_phrase_matches(boundary_text, boundary_doc) == set()
