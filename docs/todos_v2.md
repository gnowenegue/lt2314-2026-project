# Project Todo List

## 1. Setup

- [x] Set up the Python environment and project structure.
- [x] Download CAD and HurtLex.

## 2. Dataset Preparation

- [x] Inspect and clean CAD.
- [x] Map the 6 CAD categories to Abusive / Non-abusive labels.
- [x] Mark context need and link comments to their parents.

## 3. Word-Level Filtering

- [x] Match comments against HurtLex (`conservative` and `conservative + inclusive`).
- [x] Log matched words, categories and levels.

## 4. Evaluation

- [x] Write evaluation code and try it on the `dev` split.
- [ ] Run the final evaluation on the `test` split.
- [ ] Report Precision, Recall and F1 for both runs.
- [ ] Summarize false alarms by HurtLex category and CAD category.
- [ ] Summarize missed abuse by CAD category and context need.

## 5. Error Analysis

- [ ] Read a sample of missed abuse and false alarms from `test`.
- [ ] Group them into failure types.
- [ ] Note what a context-aware system would need to handle.

## 6. Paper and Presentation

- [ ] Write the course paper (about 3000 words).
- [ ] Keep the writing diary up to date.
- [ ] Prepare the oral presentation.
