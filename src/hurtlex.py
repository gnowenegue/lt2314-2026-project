"""Level 1 word-level filtering using HurtLex (v1.2)."""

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


@dataclass(frozen=True)
class HurtLexEntry:
    lemma: str
    category: str
    level: HurtLexLevel
    stereotype: bool

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        """Cast a dictionary into a HurtLexEntry object."""

        return cls(
            lemma=str(data["lemma"]),
            category=str(data["category"]),
            level=HurtLexLevel(str(data["level"])),
            stereotype=bool(data["stereotype"]),
        )


class HurtLexMatcher:
    """Matches comments against HurtLex."""

    def __init__(
        self,
        lemma_dictionary: dict[str, list[HurtLexEntry]],
        spacy_model: str = "en_core_web_sm",
    ) -> None:
        self.lemma_dictionary = lemma_dictionary
        self.nlp_model = spacy.load(spacy_model, disable=["parser", "ner"])
        self.phrase_regex_pattern = self._build_phrase_regex_pattern(
            self.lemma_dictionary
        )

    @classmethod
    def from_tsv(
        cls,
        hurtlex_path: Path | str = HURTLEX_PATH,
        spacy_model: str = "en_core_web_sm",
    ) -> Self:
        return cls(
            lemma_dictionary=cls._load_lexicon(hurtlex_path),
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
            self._match_doc(text, doc)
            for text, doc in zip(texts, docs, strict=True)
        ]

    @staticmethod
    def _load_lexicon(hurtlex_path: Path | str) -> dict[str, list[HurtLexEntry]]:
        df = pd.read_csv(hurtlex_path, sep="\t", keep_default_na=False)
        lemma_dictionary: defaultdict[
            str, list[HurtLexEntry]
        ] = defaultdict(list)

        for row in df.itertuples(index=False):
            lemma = str(row.lemma).strip().lower()

            if not lemma:
                continue

            raw_stereotype = str(row.stereotype).strip().lower()
            if raw_stereotype not in {"yes", "no"}:
                raise ValueError(
                    f"Invalid stereotype value: {row.stereotype!r}")

            entry = HurtLexEntry(
                lemma=lemma,
                category=str(row.category).strip(),
                level=HurtLexLevel(str(row.level).strip()),
                stereotype=(raw_stereotype == "yes"),
            )

            # HurtLex can repeat the same (lemma, category, level, stereotype)
            # so keep each unique entry once
            if entry not in lemma_dictionary[lemma]:
                lemma_dictionary[lemma].append(entry)

        return dict(lemma_dictionary)

    @staticmethod
    def _build_phrase_regex_pattern(
        lemma_dictionary: dict[str, list[HurtLexEntry]],
    ) -> re.Pattern[str] | None:
        phrases = [
            lemma for lemma in lemma_dictionary
            if " " in lemma or not lemma.isalnum()
        ]

        if not phrases:
            return None

        phrases.sort(key=len, reverse=True)
        joined = "|".join(re.escape(p) for p in phrases)
        # use (?<!\w)...(?!\w) instead of \b so entries starting or ending with
        # punctuation/symbols (e.g. "prof.", "ewww!") still match cleanly
        return re.compile(rf"(?<!\w)(?:{joined})(?!\w)")

    def _match_doc(self, text: str, doc: spacy.tokens.Doc) -> list[HurtLexEntry]:
        token_matches = self._find_token_matches(doc)
        phrase_matches = self._find_phrase_matches(text, doc)
        all_matches = token_matches.union(phrase_matches)

        return [
            entry
            for lemma in sorted(all_matches)
            for entry in self.lemma_dictionary[lemma]
        ]

    def _find_token_matches(self, doc: spacy.tokens.Doc) -> set[str]:
        """Match single tokens by both raw form and spaCy lemma."""

        matches: set[str] = set()

        for token in doc:
            if token.is_space or token.is_punct:
                continue

            raw_text = token.text.lower()
            lemma = token.lemma_.lower()

            if raw_text in self.lemma_dictionary:
                matches.add(raw_text)

            if lemma in self.lemma_dictionary:
                matches.add(lemma)

        return matches

    def _find_phrase_matches(
        self,
        text: str,
        doc: spacy.tokens.Doc,
    ) -> set[str]:
        """Match phrases in HurtLex entries."""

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
        # 1. Raw lowercase text preserves hyphenated entries (e.g. "ass-kisser").
        # 2. Space-joined raw tokens normalize newlines and irregular whitespace.
        # 3. Space-joined lemmas match inflected multi-word phrases.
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
    """Return predictions based on HurtLex matches."""

    predictions = []

    for entries in matches_series:
        kept = _filter_by_level(entries, level)
        predictions.append(bool(kept))

    return pd.Series(predictions, index=matches_series.index)


def _filter_by_level(
    entries: list[HurtLexEntry],
    level: HurtLexLevel | str | None = None,
) -> list[HurtLexEntry]:
    """Filter HurtLexEntry by level."""

    if level is None:
        return list(entries)

    target_level = HurtLexLevel(level)

    return [entry for entry in entries if entry.level == target_level]
