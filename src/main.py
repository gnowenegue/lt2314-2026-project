# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: LT2314 Project
#     language: python
#     name: lt2314-project
# ---

# %% [markdown]
# # Word Filtering vs. Context-Aware LLMs in Detecting Online Abuse

# %% [markdown]
# ## Setup
#
# ### Import dependencies

# %%
from pathlib import Path

import pandas as pd

from src.config import OUTPUT_DIR
from src.data import load_data
from src.hurtlex import HurtLexEntry, HurtLexMatcher, predict_from_matches
from src.metrics import (
    compute_metrics,
    evaluate_by_slice,
    evaluate_predictions
)

# %% [markdown]
# ### Global flags/configs

# %%
SPLIT = "dev"
RANDOM_SEED = 13

HURTLEX_SAMPLE_FILTER_PATH = OUTPUT_DIR / "hurtlex_sample_result.json"
HURTLEX_FILTER_PATH = OUTPUT_DIR / "hurtlex_result.json"

# %% [markdown]
# ## Level 1: Word-Level Filtering with HurtLex

# %% [markdown]
# ### Load and inspect CAD dataset

# %%
df = load_data(split=SPLIT)

print(f"Split: {SPLIT} | Total comments: {len(df):,d}")
print(f"Abusive: {df['is_abusive'].sum():,d} ({df['is_abusive'].mean():.2%})")
print(
    f"Non-abusive: {(~df['is_abusive']).sum():,d} ({(~df['is_abusive']).mean():.2%})"
)


def format_counts(series: pd.Series) -> str:
    counts = series.value_counts()
    return pd.DataFrame({
        "count": counts.map("{:,}".format),
        "percentage": (counts / len(series)).map("({:.2%})".format),
    }).rename_axis(None).to_string(header=False)


print("\nContext groups:")
print(format_counts(df["context_group"]))

print("\nNeeds previous context (annotation_Context == PreviousContent):")
print(format_counts(df["needs_context"]))

# %% [markdown]
# ### Load HurtLex lexicon and matcher

# %%
hurtlex_matcher = HurtLexMatcher.from_tsv()
total_hurtlex_entries = sum(
    len(value)
    for value in hurtlex_matcher.lemma_dictionary.values()
)

print(
    f"Loaded HurtLex EN: {len(hurtlex_matcher.lemma_dictionary):,d} unique lemmas | "
    f"{total_hurtlex_entries:,d} total entries"
)


# %% [markdown]
# #### Runs the HurtLex filtering

# %%
def _parse_hurtlex_entry(raw_matches: list[dict]) -> list[HurtLexEntry]:
    return [HurtLexEntry.from_dict(item) for item in raw_matches]


def run_hurtlex_filter(
    input_df: pd.DataFrame,
    matcher: HurtLexMatcher,
    output_path: Path,
    force: bool = False
) -> pd.DataFrame:
    """Run HurtLex matching on a DataFrame and save the results to JSON."""

    if output_path.exists() and not force:
        cached_df = pd.read_json(output_path)
        cached_df["hurtlex_matches"] = cached_df["hurtlex_matches"].apply(
            _parse_hurtlex_entry
        )
        print(f"Loaded cached Level 1 filtering result from {output_path}")
        return cached_df

    filtered_df = input_df.copy()
    filtered_df["hurtlex_matches"] = matcher.match_texts(
        input_df["text"].tolist()
    )
    filtered_df["pred_conservative"] = predict_from_matches(
        filtered_df["hurtlex_matches"], level="conservative"
    )
    filtered_df["pred_all"] = predict_from_matches(
        filtered_df["hurtlex_matches"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered_df.to_json(output_path, orient="records", indent=2)
    print(f"Saved Level 1 filtering result to {output_path}")

    return filtered_df


sample_df = df.sample(5, random_state=RANDOM_SEED)
sample_result_df = run_hurtlex_filter(
    sample_df,
    hurtlex_matcher,
    HURTLEX_SAMPLE_FILTER_PATH,
    False
)

result_df = run_hurtlex_filter(df, hurtlex_matcher, HURTLEX_FILTER_PATH, False)

# %% [markdown]
# ### Evaluation metrics on level 1

# %%
# pred_all = result_df["hurtlex_matches"].astype(bool)

# metrics_all = compute_metrics(result_df["is_abusive"], pred_all)
# print(metrics_all)

result_df["pred_all"] = result_df["hurtlex_matches"].astype(bool)
overall_df = evaluate_predictions(
    result_df,
    {"conservative": "pred_conservative", "all": "pred_all"}
)
overall_df.round(4)

# %%
# Break down by context depth (no_parent, single_parent, multi_turn)
evaluate_by_slice(result_df, "context_group", "pred_all").round(4)

# %%
# Break down by whether human annotators needed previous context (True / False)
evaluate_by_slice(result_df, "needs_context", "pred_all").round(4)
