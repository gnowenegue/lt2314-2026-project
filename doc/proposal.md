# Word Filtering vs. Context-Aware LLMs in Detecting Online Abuse

**Course:** LT2314 Language Technology Resources (2026)\
**Author:** Eugene Wong

---

## Problem Statement

Online abuse causes real harm, yet it remains difficult for automated systems to detect reliably. Part of the problem is that free expression creates a gray area between abusive language and open debate. Because context matters so much on that boundary, detection systems often end up with both **missed abuse (false negatives)** and **false alarms (false positives)**.

---

## Research Questions

1. **Word level:** How often does word-level filtering produce missed abuse (false negatives) and false alarms (false positives)?
2. **Sentence level:** How much does sentence-level detection with LLMs improve over word level?
3. **Conversation level:** For comments that are still unclear on their own, how much does conversation-level context improve LLM detection?

---

## Overview

Using the **Contextual Abuse Dataset** as a human-labeled gold standard and **HurtLex** as a **word-level** baseline, this project compares three levels of detection on Reddit comments: **word level** (matching against HurtLex), **sentence level** (evaluating each comment on its own with `Qwen3.5-9B` and `Qwen3Guard-Gen-8B`), and **conversation level** (giving both models the parent comment or thread). Tracking the same comments across all three levels measures how much each step reduces missed abuse (false negatives) and false alarms (false positives), and an error analysis of the remaining disagreements shows where LLMs still fall short.

---

## Resources and Models

- **Gold Standard Dataset:** [**Contextual Abuse Dataset**](https://zenodo.org/records/4881008). A Reddit dataset of ~26,500 unique posts and comments annotated by humans into 6 categories: `IdentityDirectedAbuse`, `AffiliationDirectedAbuse`, `PersonDirectedAbuse`, `Neutral`, `CounterSpeech`, and `Slur`. Each comment also links back to the post or comment it replied to, and notes whether the annotators needed that earlier context to judge it.
- **Word-Level Baseline:** [**HurtLex**](https://github.com/valeriobasile/hurtlex). A lexicon of ~6,000 unique offensive and hateful words (~8,200 entries across 17 semantic categories), with each entry marked as either `conservative` (direct) or `inclusive` (indirect).
- **Models:**
  - [**Qwen3.5-9B**](https://huggingface.co/Qwen/Qwen3.5-9B): A general-purpose open-weight LLM for classification and reasoning.
  - [**Qwen3Guard-Gen-8B**](https://huggingface.co/Qwen/Qwen3Guard-Gen-8B): A safety-tuned moderation model from the Qwen3 family.

---

## Experiment Tasks

1. **Prepare the dataset:** Organize the CAD comments into Abusive vs. Non-abusive and group them by available context: no parent, 1 parent reply (`depth = 1`), or multi-turn thread (`depth > 1`).
2. **Level 1 (Word level):** Check each comment against HurtLex. Flag a comment as abusive if it contains any HurtLex word, and log the matched semantic category and `conservative`/`inclusive` level.
3. **Level 2 (Sentence level):** Run each comment on its own through `Qwen3.5-9B` and `Qwen3Guard-Gen-8B` without showing any parent comments.
4. **Level 3 (Conversation level):** Run the comments that have parent context (`depth = 1` and `depth > 1`) through both models again, this time including the parent thread so the model can see what the user is replying to.
5. **Analyze mistakes:** Compare all three levels against CAD's human labels, and read through a sample of the remaining **conversation-level** disagreements to see why the LLMs still got them wrong.

---

## Evaluation

- **Scores Against the Gold Standard:** Compute Precision, Recall, and F1-score across all three levels against CAD's human labels. Break down errors into **missed abuse (false negatives)** and **false alarms (false positives)**, and check which HurtLex categories trigger the most false alarms.
- **Progression Across Levels:** Track the same comments from **word level** to **sentence level** to **conversation level**:
  - How many **word-level** missed abuse and false alarm cases does **sentence level** fix (and does it introduce new ones)?
  - How many remaining **sentence-level** errors does **conversation level** fix?
  - Compare **sentence level** vs. **conversation level** on comments where human annotators needed context versus those they did not, and on single-parent (`depth = 1`) vs. multi-turn (`depth > 1`) threads.
- **Error Analysis:** Group the sampled **conversation-level** mistakes into clear failure types to show what still causes missed abuse and false alarms in modern LLMs.
