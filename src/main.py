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
#     display_name: lt2314-2026-project (3.12.16)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Word Filtering vs. Context-Aware LLMs in Detecting Online Abuse

# %% [markdown]
# ## Setup
#
# ### Import dependencies

# %%
import pandas as pd

from src.data import load_data

# %% [markdown]
# ### Global flags/configs

# %%
SPLIT = "dev"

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
