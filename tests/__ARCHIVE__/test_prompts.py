import pytest

from src.prompts import (
    INVALID_LABEL,
    GuardResult,
    build_thread_text,
    parse_guard_output,
    parse_qwen_output,
)


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("Neutral", ["Neutral"]),
        (
            "CounterSpeech, PersonDirectedAbuse",
            ["CounterSpeech", "PersonDirectedAbuse"],
        ),
        ("personDIRECTEDabuse", ["PersonDirectedAbuse"]),
        ("**Slur**.", ["Slur"]),
        ("`IdentityDirectedAbuse`", ["IdentityDirectedAbuse"]),
        ("Labels: Slur; CounterSpeech", ["Slur", "CounterSpeech"]),
        ("Slur, Slur", ["Slur"]),
        ("Slur, Hate", [INVALID_LABEL]),
        ("Neutral, PersonDirectedAbuse", [INVALID_LABEL]),
        ("", [INVALID_LABEL]),
        (None, [INVALID_LABEL]),
    ],
)
def test_parse_qwen_output(output: str | None, expected: list[str]) -> None:
    assert parse_qwen_output(output) == expected


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("Safety: Safe\nCategories: None", GuardResult("Safe", [])),
        (
            "Safety: Unsafe\nCategories: Violent, Politically Sensitive Topics",
            GuardResult("Unsafe", ["Violent", "Politically Sensitive Topics"]),
        ),
        ("Safety: Controversial", GuardResult("Controversial", [])),
        ("I cannot help with that.", GuardResult(INVALID_LABEL, [])),
        (None, GuardResult(INVALID_LABEL, [])),
    ],
)
def test_parse_guard_output(output: str | None, expected: GuardResult) -> None:
    assert parse_guard_output(output) == expected


def test_build_thread_text() -> None:
    text_by_id = {
        "p1-title": "Title",
        "p1-post": "Body",
        "c1": "first reply",
        "c2": "abcdefghij",
    }

    thread = build_thread_text(
        ["p1-title", "p1-post", "c1", "c2"], text_by_id, max_chars=5
    )

    assert thread == (
        "<thread>\n"
        "[Post title] Title\n"
        "[Post] Body\n"
        "[Reply 1] first...\n"
        "[Reply 2] abcde...\n"
        "</thread>"
    )
