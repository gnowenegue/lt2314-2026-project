# Where Word Filtering Fails in Detecting Online Abuse

**Course:** LT2314 Language Technology Resources (2026)\
**Author:** Eugene Wong

---

## Problem Statement

Online abuse causes real harm, yet it remains difficult for automated systems to detect reliably. Part of the problem is that free expression creates a gray area between abusive language and open debate. Because context matters so much on that boundary, detection systems often end up with both **missed abuse (false negatives)** and **false alarms (false positives)**. This project measures how well word-level filtering works on its own, and whether it misses more abuse when a comment can only be understood by reading what came before it.

---

## Research Questions

1. **Word level:** How often does word-level filtering produce missed abuse (false negatives) and false alarms (false positives)?
2. **Error sources:** Which kinds of words and which types of abuse account for the most errors?
3. **Context:** Is abuse missed more often when human annotators needed earlier comments to recognize it?

---

## Overview

Using the **Contextual Abuse Dataset** as a human-labeled gold standard and **HurtLex** as a **word-level** filter, this project measures how often word-level filtering misses abuse or raises false alarms in Reddit comments. It then looks at which HurtLex categories cause false alarms and which CAD abuse types are missed, and whether abuse is missed more often when annotators needed earlier context. Finally, an error analysis of a sample of these mistakes shows what word filtering cannot see.

---

## Resources

- **Gold Standard Dataset:** [**Contextual Abuse Dataset**](https://zenodo.org/records/4881008). A Reddit dataset of ~26,500 unique posts and comments annotated by humans into 6 categories: `IdentityDirectedAbuse`, `AffiliationDirectedAbuse`, `PersonDirectedAbuse`, `Neutral`, `CounterSpeech`, and `Slur`. Each comment also links back to the post or comment it replied to, and notes whether the annotators needed that earlier context to judge it.
- **Word-Level Filter:** [**HurtLex**](https://github.com/valeriobasile/hurtlex). A lexicon of ~6,000 unique offensive and hateful words (~8,200 entries across 17 semantic categories), with each entry marked as either `conservative` (direct) or `inclusive` (indirect).

---

## Experiment Tasks

1. **Prepare the dataset:** Organize the CAD comments into Abusive (`IdentityDirectedAbuse`, `AffiliationDirectedAbuse`, `PersonDirectedAbuse`) and Non-abusive (`Neutral`, `CounterSpeech`, `Slur`, where `Slur` marks non-hateful uses), keeping their original CAD category. Mark whether the annotators needed earlier context.
2. **Word-level filtering:** Check each comment against HurtLex. Flag a comment as abusive if it contains any HurtLex word, and log the matched semantic category and `conservative`/`inclusive` level. Run this twice: once with `conservative` entries only, and once with all entries.
3. **Break down errors:** Compare both runs against CAD's human labels. Break down false alarms by HurtLex category and CAD category, and missed abuse by CAD category and context need.
4. **Analyze mistakes:** Read through a sample of the missed abuse and false alarm cases to see why word filtering got them wrong.

---

## Evaluation

- **Scores Against the Gold Standard:** Compute Precision, Recall, and F1-score for both the `conservative` and `conservative + inclusive` runs against CAD's human labels, and break down errors into **missed abuse (false negatives)** and **false alarms (false positives)**.
- **Breakdown of Errors:**
  - Which HurtLex categories cause the most false alarms, by count and by share of their flags?
  - Which abuse types are missed most often, and how often are `CounterSpeech` and `Slur` comments wrongly flagged as abusive?
  - Among abusive comments, compare how much abuse is missed when human annotators needed context versus when they did not. For non-abusive comments, CAD's context flag is fixed by the label, so false alarms are not compared this way.
- **Error Analysis:** Group the sampled mistakes into clear failure types to show what still causes missed abuse and false alarms in word filtering, and what a context-aware system would need to handle.

---

## Future Work

The same comments could later be run through LLMs such as [**Qwen3.5-9B**](https://huggingface.co/Qwen/Qwen3.5-9B) and [**Qwen3Guard-Gen-8B**](https://huggingface.co/Qwen/Qwen3Guard-Gen-8B), first on their own (**sentence level**) and then with their parent thread (**conversation level**), to test how many of the word-level mistakes found here they actually fix.
