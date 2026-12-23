from pathlib import Path

import pandas as pd
import pytest

from src.hurtlex import (
    HurtLexEntry,
    HurtLexLevel,
    HurtLexMatcher,
    _parse_stereotype,
    filter_by_level,
    predict_from_matches,
)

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
    "ass-kisser": [HurtLexEntry("ass-kisser", "cds", HurtLexLevel.INCLUSIVE, False)],
}


@pytest.fixture(scope="module")
def matcher() -> HurtLexMatcher:
    return HurtLexMatcher(SAMPLE_LEXICON)


def test_match_texts_end_to_end(matcher: HurtLexMatcher) -> None:
    texts = [
        "morons\nand homophobic slurs",
        "Have a nice day.",
        "What an ass.",
    ]

    # results line up with the inputs, and matches come out sorted by lemma
    assert matcher.match_texts(texts) == [
        [
            HurtLexEntry("homophobic slur", "om", HurtLexLevel.CONSERVATIVE, False),
            HurtLexEntry("moron", "ddp", HurtLexLevel.CONSERVATIVE, True),
        ],
        [],
        [
            HurtLexEntry("ass", "an", HurtLexLevel.INCLUSIVE, False),
            HurtLexEntry("ass", "asf", HurtLexLevel.INCLUSIVE, False),
        ],
    ]


def test_parse_stereotype() -> None:
    assert _parse_stereotype(True) is True
    assert _parse_stereotype(" Yes ") is True
    assert _parse_stereotype("no") is False

    with pytest.raises(ValueError):
        _parse_stereotype("maybe")


def test_filter_by_level() -> None:
    inclusive = HurtLexEntry("ass", "an", HurtLexLevel.INCLUSIVE, False)
    conservative = HurtLexEntry("moron", "ddp", HurtLexLevel.CONSERVATIVE, True)
    entries = [inclusive, conservative]

    # no level keeps everything
    assert filter_by_level(entries) == entries
    # level can be given as a string or as the enum
    assert filter_by_level(entries, "inclusive") == [inclusive]
    assert filter_by_level(entries, HurtLexLevel.CONSERVATIVE) == [conservative]

    with pytest.raises(ValueError):
        filter_by_level(entries, "not a level")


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

    # plurals match via lemmatization; exact inflected forms match via raw form
    doc = matcher.nlp_model("Those morons and bitches are fucking wrong.")
    matched = matcher._find_token_matches(doc)
    assert matched == {"moron", "bitch", "fucking"}


def test_find_phrase_matches(matcher: HurtLexMatcher) -> None:
    text = "Stop using Homophobic Slurs and ass-kisser here."
    doc = matcher.nlp_model(text)
    matched = matcher._find_phrase_matches(text, doc)
    assert matched == {"homophobic slur", "ass-kisser"}

    # punctuation keeps tokens separated across sentence boundaries
    boundary_text = "Not homophobic. Slurs are bad."
    boundary_doc = matcher.nlp_model(boundary_text)
    assert matcher._find_phrase_matches(boundary_text, boundary_doc) == set()


def test_predict_from_matches() -> None:
    inclusive = HurtLexEntry("ass", "an", HurtLexLevel.INCLUSIVE, False)
    conservative = HurtLexEntry("moron", "ddp", HurtLexLevel.CONSERVATIVE, True)
    matches = pd.Series([[], [inclusive], [conservative]], index=[10, 11, 12])

    # no level: any match counts, and the original index is kept
    assert predict_from_matches(matches).tolist() == [False, True, True]
    assert predict_from_matches(matches).index.tolist() == [10, 11, 12]
    # with a level: only matches at that level count
    assert predict_from_matches(matches, "conservative").tolist() == [
        False,
        False,
        True,
    ]
