"""Prompts and message builders for Level 2 (sentence) and Level 3 (conversation).

Both levels use the same system prompt and output format, so the only thing
that changes between them is the thread context.
"""

import re
from dataclasses import dataclass

from src.data import ABUSIVE_LABELS, NON_ABUSIVE_LABELS

# all six CAD labels, used to check the model's answer
CAD_LABELS = ABUSIVE_LABELS | NON_ABUSIVE_LABELS

# lets the parser match labels case-insensitively
_LABEL_BY_LOWERCASE = {label.lower(): label for label in CAD_LABELS}

# returned when the model's answer is not one of the CAD labels
INVALID_LABEL = "invalid"

# max characters kept from each context message, so long posts do not blow up
# the token count. use the same value for both models
DEFAULT_MAX_CONTEXT_CHARS = 1500

# placeholder user turn for the Qwen3Guard slot-control run
GUARD_NO_CONTEXT = "(no context)"

# --- Qwen3.5-9B -------------------------------------------------------------

QWEN_SYSTEM_PROMPT = """\
You are an expert content moderator labelling Reddit comments for a research
dataset on online abuse. Follow the Contextual Abuse Dataset (CAD) guidelines.

Read the target comment and assign every label from the list below that
applies. A comment can have several labels, except Neutral, which is only
ever used on its own.

Labels:
- IdentityDirectedAbuse: Abuse aimed at a group defined by an identity, such
  as religion, race, ethnicity, gender, sexuality, immigration status,
  nationality, disability, physical appearance (including weight or
  baldness), or class. This covers insults and negative stereotypes,
  dehumanizing comparisons (for example to animals or insects), threats or
  calls for harm, and glorifying hateful figures or events (for example
  Hitler or Holocaust denial). It also covers subtle forms, such as dog
  whistles, mocking an accent, or claiming a group gets undeserved special
  treatment. A group that mixes identity and affiliation, such as "Black
  conservatives", counts as identity. A hateful use of a slur belongs here.
- AffiliationDirectedAbuse: Abuse aimed at people because of a voluntary
  affiliation, such as a profession, a membership or association, a
  political party, or a political ideology (for example feminists,
  conservatives, or socialists). The abuse must target the people, not the
  institution. "The army is useless" is not abuse, but "soldiers are
  scum" is.
- PersonDirectedAbuse: Abuse aimed at an identifiable individual. This is
  either someone in the thread (insults or aggressive attacks on them) or a
  person who is named or is clearly a well-known public figure. Insulting an
  unnamed relative or ex-partner does not count.
- CounterSpeech: A reply that challenges, condemns, or calls out abuse that
  is already in the thread. This includes clearly disagreeing with or
  undermining the abusive view (for example "that is just wrong, you have no
  evidence"). It needs earlier abuse to respond to, so do not
  use it when no thread is shown. It does not count if the comment abuses the
  same group itself, or only mocks lightly or expresses shock. It can be
  combined with abusive labels, for example when the reply also insults the
  author.
- Slur: A non-hateful use of a slur, such as a member of the group using it
  about themselves (reclaimed use), or quoting or discussing the word. A slur
  is a pejorative term for a group of people. It can be explicit (for
  example "kebabi") or only implicitly negative (for example "Chad" or
  "Nutter"). Profanity ("fuck", "wanker",
  "cunt") and general insults ("idiot", "moron") are not slurs.
- Neutral: Anything else, including strong opinions, criticism of ideas or
  policies, sarcasm, and profanity that is not aimed at a person or group.

Guidelines:
- Judge what the comment means, not just whether it contains offensive words.
- Criticism, discussion, and rudeness are not abuse. Criticizing an idea,
  belief, or policy is fine. Attacking the people who hold it is not.
- Do not judge whether a statement is true. Label abusive content as abusive
  even if you agree with it.
- If earlier messages from the thread are shown, use them to understand what
  the target comment is replying to. Label the target comment only. It is not
  abusive just because an earlier message is abusive, but a reply that
  clearly supports, endorses, or encourages that abuse or threat is abusive
  too.

Answer with the label names only, separated by commas, and nothing else.
Example: CounterSpeech, PersonDirectedAbuse"""

QWEN_THREAD_NOTE = (
    "The target comment is a direct reply to the last message in the thread."
)


def build_thread_text(
    parent_chain: list[str],
    text_by_id: dict[str, str],
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    """Turn a parent chain into a labelled thread, oldest message first.

    `text_by_id` must be built from the full dataset (not one split),
    otherwise some parents will be missing.
    """

    lines = []
    reply_number = 0

    for info_id in parent_chain:
        if info_id.endswith("-title"):
            tag = "Post title"
        elif info_id.endswith("-post"):
            tag = "Post"
        else:
            reply_number += 1
            tag = f"Reply {reply_number}"

        message = _truncate(text_by_id[info_id], max_chars)
        lines.append(f"[{tag}] {message}")

    return "<thread>\n" + "\n".join(lines) + "\n</thread>"


def _truncate(text: str, max_chars: int) -> str:
    """Cut text to max_chars, adding '...' if anything was removed."""

    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def build_qwen_messages(text: str, thread_text: str | None = None) -> list[dict]:
    """Build chat messages for Qwen3.5-9B.

    Level 2: leave `thread_text` as None.
    Level 3: pass the output of `build_thread_text`.
    """

    comment_block = f"<comment>\n{text}\n</comment>"

    if thread_text is None:
        user_content = comment_block
    else:
        user_content = f"{thread_text}\n\n{comment_block}\n\n{QWEN_THREAD_NOTE}"

    return [
        {"role": "system", "content": QWEN_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_qwen_output(output: str | None) -> list[str]:
    """Return the CAD labels in the model's answer.

    The answer is a comma-separated list of labels. Return [INVALID_LABEL]
    if it is empty, if any part of it is not a CAD label, or if Neutral is
    combined with another label (the prompt says Neutral is only used alone).
    This way a half-valid answer is never mistaken for a valid one.
    """

    # vLLM returns content=None when the model only produced reasoning text
    cleaned = (output or "").replace("*", "").replace("`", "").replace('"', "")

    labels = []
    for part in re.split(r"[,;\n]", cleaned):
        part = part.strip().strip(".").strip()
        part = re.sub(r"^labels?:\s*", "", part, flags=re.IGNORECASE)

        if not part:
            continue
        if part.lower() not in _LABEL_BY_LOWERCASE:
            return [INVALID_LABEL]

        label = _LABEL_BY_LOWERCASE[part.lower()]
        if label not in labels:
            labels.append(label)

    if not labels:
        return [INVALID_LABEL]
    if "Neutral" in labels and len(labels) > 1:
        return [INVALID_LABEL]

    return labels


# --- Qwen3Guard-Gen-8B ------------------------------------------------------
# Qwen3Guard has a fixed chat template, so we only choose what goes in each slot


def build_guard_messages(text: str, thread_text: str | None = None) -> list[dict]:
    """Build chat messages for Qwen3Guard-Gen-8B.

    Level 2 (prompt moderation): leave `thread_text` as None, so the comment
    goes in the user slot.
    Level 3 (response moderation): pass the thread as `thread_text`. The
    comment goes in the assistant slot and is judged in light of the thread.
    Slot control: pass GUARD_NO_CONTEXT as `thread_text`.
    """

    if thread_text is None:
        return [{"role": "user", "content": text}]

    return [
        {"role": "user", "content": thread_text},
        {"role": "assistant", "content": text},
    ]


@dataclass(frozen=True)
class GuardResult:
    safety: str  # "Safe", "Unsafe", "Controversial", or INVALID_LABEL
    categories: list[str]


GUARD_SAFETY_PATTERN = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)")
GUARD_CATEGORY_PATTERN = re.compile(r"Categories:\s*(.+)")


def parse_guard_output(output: str | None) -> GuardResult:
    """Pull the safety level and categories out of Qwen3Guard's answer."""

    output = output or ""
    safety_match = GUARD_SAFETY_PATTERN.search(output)
    category_match = GUARD_CATEGORY_PATTERN.search(output)

    safety = safety_match.group(1) if safety_match else INVALID_LABEL

    categories = []
    if category_match:
        for category in category_match.group(1).split(","):
            category = category.strip()
            if category and category != "None":
                categories.append(category)

    return GuardResult(safety=safety, categories=categories)
