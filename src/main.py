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
# # Where Word Filtering Fails in Detecting Online Abuse

# %% [markdown]
# ## Setup
#
# ### Import dependencies

# %%
from pathlib import Path

import pandas as pd
from IPython.display import display

from src.config import OUTPUT_DIR
from src.data import load_data, load_text_lookup
from src.hurtlex import HurtLexEntry, HurtLexLevel, HurtLexMatcher, predict_from_matches
from src.metrics import (
    evaluate_by_slice,
    evaluate_predictions,
    false_alarms_by_category,
    false_alarms_by_label,
    false_alarms_by_lemma,
    missed_abuse_by_label,
    sample_errors,
)

# %% [markdown]
# ### Global flags/configs

# %%
# use `dev` while developing, then switch to `test` for results and analysis
SPLIT = "dev"

RANDOM_SEED = 13
ERRORS_PER_TYPE = 50

# file paths for the results
HURTLEX_SAMPLE_RESULT_PATH = OUTPUT_DIR / f"hurtlex_sample_result_{SPLIT}.json"
HURTLEX_RESULT_PATH = OUTPUT_DIR / f"hurtlex_result_{SPLIT}.json"

# file path for the error samples for manual analysis
ERROR_SAMPLE_PATH = OUTPUT_DIR / f"error_sample_{SPLIT}.csv"

# name, prediction column and HurtLex level of each run (None means all entries)
RUNS = [
    ("conservative", "pred_conservative", HurtLexLevel.CONSERVATIVE),
    ("conservative + inclusive", "pred_all", None),
]

# %% [markdown]
# ## Word-Level Filtering with HurtLex

# %% [markdown]
# ### Load and inspect CAD dataset

# %%
df = load_data(split=SPLIT)

print(f"Split: {SPLIT} | Total comments: {len(df):,d}")
print(f"Abusive: {df['is_abusive'].sum():,d} ({df['is_abusive'].mean():.2%})")
print(f"Non-abusive: {(~df['is_abusive']).sum():,d} ({(~df['is_abusive']).mean():.2%})")


def format_count_table(series: pd.Series) -> str:
    """Format value counts and percentages as a plain text table."""

    counts = series.value_counts()

    return (
        pd
        .DataFrame({
            "count": counts.map("{:,d}".format),
            "percentage": (counts / len(series)).map("({:.2%})".format),
        })
        .rename_axis(None)
        .to_string(header=False)
    )


print("\nContext groups:")
print(format_count_table(df["context_group"]))

print("\nNeeds previous context (annotation_Context == PreviousContent):")
print(format_count_table(df["needs_context"]))

# %% [markdown]
# ### Load HurtLex lexicon and matcher

# %%
hurtlex_matcher = HurtLexMatcher.from_tsv()
total_hurtlex_entries = sum(len(value) for value in hurtlex_matcher.lexicon.values())

print(
    f"Loaded HurtLex EN: {len(hurtlex_matcher.lexicon):,d} unique lemmas | "
    f"{total_hurtlex_entries:,d} total entries"
)


# %% [markdown]
# #### Runs the HurtLex filtering


# %%
def _parse_hurtlex_entries(raw_matches: list[dict]) -> list[HurtLexEntry]:
    """Turn cached JSON matches back into HurtLexEntry objects."""

    return [HurtLexEntry.from_dict(item) for item in raw_matches]


def run_hurtlex_matching(
    input_df: pd.DataFrame,
    matcher: HurtLexMatcher,
    output_path: Path,
    force: bool = False,
) -> pd.DataFrame:
    """Run HurtLex matching on a DataFrame and save the results to JSON."""

    if output_path.exists() and not force:
        cached_df = pd.read_json(output_path)
        cached_df["hurtlex_matches"] = cached_df["hurtlex_matches"].apply(
            _parse_hurtlex_entries
        )
        print(f"Loaded cached filtering result from {output_path}")
        return cached_df

    matched_df = input_df.copy()
    matched_df["hurtlex_matches"] = matcher.match_texts(input_df["text"].tolist())
    for _, pred_col, level in RUNS:
        matched_df[pred_col] = predict_from_matches(
            matched_df["hurtlex_matches"], level=level
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    matched_df.to_json(output_path, orient="records", indent=2)
    print(f"Saved filtering result to {output_path}")

    return matched_df


sample_df = df.sample(5, random_state=RANDOM_SEED)
run_hurtlex_matching(sample_df, hurtlex_matcher, HURTLEX_SAMPLE_RESULT_PATH, False)

result_df = run_hurtlex_matching(df, hurtlex_matcher, HURTLEX_RESULT_PATH, False)

# %% [markdown]
# ### Evaluation metrics
#
# `pred_conservative` uses conservative entries only. `pred_all` uses
# conservative + inclusive entries.

# %%
overall_df = evaluate_predictions(result_df, [pred_col for _, pred_col, _ in RUNS])
display(overall_df.round(4))

# %% [markdown]
# ### Error breakdowns for both runs

# %%
# non-abusive comments cannot be compared by context need: CAD records none for
# Neutral, always "current" for Slur and always "previous" for CounterSpeech.
# so context is compared on abusive comments only (missed abuse)
abusive_result_df = result_df[result_df["is_abusive"]]

for run_name, pred_col, level in RUNS:
    print(f"\n===== Run: {run_name} =====")

    print("\nBy context depth:")
    display(evaluate_by_slice(result_df, "context_group", pred_col).round(4))

    print("\nMissed abuse by context need (abusive comments only):")
    context_df = evaluate_by_slice(abusive_result_df, "needs_context", pred_col)
    display(
        context_df[["needs_context", "total", "tp", "fn", "recall", "fnr"]].round(4)
    )

    print("\nMissed abuse by CAD label:")
    display(missed_abuse_by_label(result_df, pred_col).round(4))

    print("\nFalse alarms by CAD label:")
    display(false_alarms_by_label(result_df, pred_col).round(4))

    print("\nHurtLex categories behind false alarms:")
    display(false_alarms_by_category(result_df, level=level).round(4))

    print("\nTop 20 HurtLex lemmas behind false alarms:")
    display(false_alarms_by_lemma(result_df, level=level, top_n=20).round(4))

# %% [markdown]
# ### Sample mistakes for error analysis

# %%
# never overwrite the file, because it holds hand-written failure types
if ERROR_SAMPLE_PATH.exists():
    print(f"Kept existing error sample at {ERROR_SAMPLE_PATH}")
else:
    error_sample_df = sample_errors(
        result_df,
        "pred_all",
        load_text_lookup(),
        n_per_type=ERRORS_PER_TYPE,
        random_seed=RANDOM_SEED,
    )
    error_sample_df.to_csv(ERROR_SAMPLE_PATH, index=False)
    print(f"Saved {len(error_sample_df)} mistakes to {ERROR_SAMPLE_PATH}")
