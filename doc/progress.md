# Progress Tracking

## Dataset preparation

### CAD (`src/data.py`)

- Load CAD v1.1 by split, clean comment text, and aggregate annotator rows per comment
- Build binary `is_abusive` target (`IdentityDirectedAbuse`, `AffiliationDirectedAbuse`, `PersonDirectedAbuse` vs. `Neutral`, `CounterSpeech`, `Slur`)
- Extract `needs_context` flag (`PreviousContent`) for context-dependent evaluation
- Build parent mapping and chain across the full dataset (resolving parents across splits)
- Group comments by context depth (`ContextGroup`):
  - `no_parent` (`depth = 0`)
  - `single_parent` (`depth = 1`)
  - `multi_turn` (`depth >= 2`)

## Level 1: Word level

### HurtLex (`src/hurtlex.py`)

- Load HurtLex v1.2 (EN) into a lemma dictionary
- Deduplicate entries
- Load spaCy (`en_core_web_sm`) for tokenization and lemmatization
- Match comments against HurtLex for single tokens (raw + lemma) and multi-word/hyphenated phrases
- Filter matches by `level` (`conservative` vs. `inclusive`) and generate binary predictions

---
<!--

## Level 2: Sentence level

## Level 3: Conversation level

## Paper

-->
