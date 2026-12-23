"""Word-level filtering using HurtLex (v1.2)."""

import re
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Self

import pandas as pd
import spacy

from src.config import HURTLEX_PATH

HURTLEX_CATEGORY_NAMES: dict[str, str] = {
    "ps": "negative stereotypes ethnic slurs",
    "rci": "locations and demonyms",
    "pa": "professions and occupations",
    "ddf": "physical disabilities and diversity",
    "ddp": "cognitive disabilities and diversity",
    "dmc": "moral and behavioral defects",
    "is": "words related to social and economic disadvantage",
    "or": "plants",
    "an": "animals",
    "asm": "male genitalia",
    "asf": "female genitalia",
    "pr": "words related to prostitution",
    "om": "words related to homosexuality",
    "qas": "with potential negative connotations",
    "cds": "derogatory words",
    "re": "felonies and words related to crime and immoral behavior",
    "svp": "words related to the seven deadly sins of the Christian tradition",
}


class HurtLexLevel(StrEnum):
    CONSERVATIVE = "conservative"
    INCLUSIVE = "inclusive"


def _parse_stereotype(value: object) -> bool:
    """Parse a stereotype flag that is a bool or a "yes"/"no" string."""

    if isinstance(value, bool):
        return value

    text = str(value).strip().lower()
    if text not in {"yes", "no"}:
        raise ValueError(f"Invalid stereotype value: {value!r}")

    return text == "yes"


@dataclass(frozen=True)
class HurtLexEntry:
    lemma: str
    category: str
    level: HurtLexLevel
    stereotype: bool

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        """Build a HurtLexEntry from a dict, normalizing the lemma."""

        return cls(
            lemma=str(data["lemma"]).strip().lower(),
            category=str(data["category"]).strip(),
            level=HurtLexLevel(str(data["level"]).strip()),
            stereotype=_parse_stereotype(data["stereotype"]),
        )


class HurtLexMatcher:
    """Matches comments against HurtLex."""

    def __init__(
        self,
        lexicon: dict[str, list[HurtLexEntry]],
        spacy_model: str = "en_core_web_sm",
    ) -> None:
        """Store the lexicon, load spaCy and build the phrase regex."""

        self.lexicon = lexicon
        self.nlp_model = spacy.load(spacy_model, disable=["parser", "ner"])
        self.phrase_regex_pattern = self._build_phrase_regex_pattern(self.lexicon)

    @classmethod
    def from_tsv(
        cls,
        hurtlex_path: Path | str = HURTLEX_PATH,
        spacy_model: str = "en_core_web_sm",
    ) -> Self:
        """Create a matcher from the HurtLex TSV file."""

        return cls(
            lexicon=cls._load_lexicon(hurtlex_path),
            spacy_model=spacy_model,
        )

    def match_text(self, text: str) -> list[HurtLexEntry]:
        """Match a single comment string against HurtLex."""

        doc = self.nlp_model(text)
        return self._match_doc(text, doc)

    def match_texts(
        self,
        texts: list[str],
        batch_size: int = 256,
    ) -> list[list[HurtLexEntry]]:
        """Match a list of comment strings efficiently with spaCy's pipe."""

        docs = self.nlp_model.pipe(texts, batch_size=batch_size)

        return [
            self._match_doc(text, doc) for text, doc in zip(texts, docs, strict=True)
        ]

    @staticmethod
    def _load_lexicon(hurtlex_path: Path | str) -> dict[str, list[HurtLexEntry]]:
        """Load HurtLex into a map from each lemma to its entries."""

        df = pd.read_csv(hurtlex_path, sep="\t", keep_default_na=False)
        lexicon: defaultdict[str, list[HurtLexEntry]] = defaultdict(list)

        for row in df.to_dict("records"):
            entry = HurtLexEntry.from_dict(row)

            if not entry.lemma:
                continue

            # HurtLex can repeat the same (lemma, category, level, stereotype)
            # so keep each unique entry once
            if entry not in lexicon[entry.lemma]:
                lexicon[entry.lemma].append(entry)

        return dict(lexicon)

    @staticmethod
    def _build_phrase_regex_pattern(
        lexicon: dict[str, list[HurtLexEntry]],
    ) -> re.Pattern[str] | None:
        """Build one regex for every entry that is not a single plain word."""

        # multi-word, hyphenated or punctuated entries can't be matched
        # token by token, so they go through the regex instead
        phrases = [lemma for lemma in lexicon if not lemma.isalnum()]

        if not phrases:
            return None

        # longest first, so the longer phrase wins when two start at the same place
        phrases.sort(key=len, reverse=True)
        joined = "|".join(re.escape(p) for p in phrases)
        # use (?<!\w)...(?!\w) instead of \b so entries starting or ending with
        # punctuation/symbols (e.g. "prof.", "ewww!") still match cleanly
        return re.compile(rf"(?<!\w)(?:{joined})(?!\w)")

    def _match_doc(self, text: str, doc: spacy.tokens.Doc) -> list[HurtLexEntry]:
        """Collect the entries for all words and phrases found in one comment."""

        token_matches = self._find_token_matches(doc)
        phrase_matches = self._find_phrase_matches(text, doc)
        all_matches = token_matches.union(phrase_matches)

        return [entry for lemma in sorted(all_matches) for entry in self.lexicon[lemma]]

    def _find_token_matches(self, doc: spacy.tokens.Doc) -> set[str]:
        """Match single tokens by both raw form and spaCy lemma."""

        matches: set[str] = set()

        for token in doc:
            if token.is_space or token.is_punct:
                continue

            raw_text = token.text.lower()
            lemma = token.lemma_.lower()

            if raw_text in self.lexicon:
                matches.add(raw_text)

            if lemma in self.lexicon:
                matches.add(lemma)

        return matches

    def _find_phrase_matches(
        self,
        text: str,
        doc: spacy.tokens.Doc,
    ) -> set[str]:
        """Find multi-word, hyphenated and punctuated HurtLex entries."""

        if self.phrase_regex_pattern is None:
            return set()

        raw_tokens: list[str] = []
        lemma_tokens: list[str] = []

        for token in doc:
            if token.is_space:
                continue

            raw_tokens.append(token.text.lower())
            lemma_tokens.append(token.lemma_.lower())

        matches: set[str] = set()
        # search three normalized views of the comment:
        # 1. raw lowercase text preserves hyphenated entries (e.g. "ass-kisser").
        # 2. space-joined raw tokens normalize newlines and irregular whitespace.
        # 3. space-joined lemmas match inflected multi-word phrases.
        candidates = (
            text.lower(),
            " ".join(raw_tokens),
            " ".join(lemma_tokens),
        )

        for candidate in candidates:
            for match in self.phrase_regex_pattern.finditer(candidate):
                matches.add(match.group(0))

        return matches


def predict_from_matches(
    matches_series: pd.Series,
    level: HurtLexLevel | str | None = None,
) -> pd.Series:
    """Predict abusive for each comment with at least one match.

    Only matches at `level` count. `level=None` keeps all levels.
    """

    predictions = []

    for entries in matches_series:
        matching_entries = filter_by_level(entries, level)
        predictions.append(bool(matching_entries))

    return pd.Series(predictions, index=matches_series.index)


def filter_by_level(
    entries: list[HurtLexEntry],
    level: HurtLexLevel | str | None = None,
) -> list[HurtLexEntry]:
    """Filter HurtLexEntry items by level. `level=None` keeps all levels."""

    if level is None:
        return list(entries)

    target_level = HurtLexLevel(level)

    return [entry for entry in entries if entry.level == target_level]
