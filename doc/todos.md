# Project Todo List

## 1. Setup

- [x] Set up Python environment, dependencies, and project directory structure.
- [x] Download **Contextual Abuse Dataset (CAD)**.
- [x] Download **HurtLex**.

## 2. Dataset Preparation (CAD)

- [x] Inspect CAD.
- [x] Clean data.
- [x] Map the 6 categories to binary gold-standard labels:
  - **Abusive:** `IdentityDirectedAbuse`, `AffiliationDirectedAbuse`, `PersonDirectedAbuse`
  - **Non-abusive:** `Neutral`, `CounterSpeech`, `Slur`
- [x] Build a parent mapping and chain.
- [x] Group comments by available parent context:
  - No parent (`depth = 0`)
  - Single parent reply (`depth = 1`)
  - Multi-turn thread (`depth > 1`)
- [x] Export cleaned CAD dataset as JSON.

## 3. Level 1: Word-Level Baseline (HurtLex)

### 3.1 Setup and run experiment

- [x] Load spaCy and model.
- [x] Parse HurtLex entries.
- [x] Clean HurtLex entries.
- [x] Define matching rules.
- [x] Run HurtLex matching:
  - `conservative` only
  - `conservative + inclusive`
- [x] Flag abusive comments and log matched words, semantic categories, and `conservative`/`inclusive` tags.

### 3.2 Evaluation

- [ ] Compute Precision, Recall, and F1-score for `conservative` vs. `conservative + inclusive`.
- [ ] Break down errors into missed abuse (FN) and false alarms (FP).
- [ ] Identify HurtLex categories that trigger the most false alarms.
- [ ] Save Level 1 predictions and error tags for tracking in Levels 2–3.
