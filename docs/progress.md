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
  - `missing_parent` (a parent somewhere up the chain is not in the dataset)

## Run experiment

### HurtLex (`src/hurtlex.py`)

- Load HurtLex v1.2 (EN) into a lemma dictionary
- Deduplicate entries
- Load spaCy (`en_core_web_sm`) for tokenization and lemmatization
- Match comments against HurtLex for single tokens (raw + lemma) and multi-word/hyphenated phrases
- Make binary predictions for two runs: `conservative` only and `conservative + inclusive`

## Evaluation

### Metrics (`src/metrics.py`)

- Compute precision, recall, F1, macro-F1, FPR and FNR for both runs
- Break down results by context group, and missed abuse by context need and CAD label
- Break down false alarms by CAD label, HurtLex category and lemma
- Sample missed abuse and false alarms to CSV for manual error analysis

### Status

- Run on the `dev` split only; the `test` run and manual error analysis are still to do
