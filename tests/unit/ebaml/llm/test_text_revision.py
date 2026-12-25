"""Tests of the revision of a text that leaves out a target or shows a key of the facts."""

import pytest
from baml_bridge.errors import BamlError
from structlog.testing import capture_logs

import baml_sdk
from ebaml.core.exceptions import RateLimitedError
from ebaml.llm.sdk_steps import SDKCall, Step
from ebaml.llm.text_revision import CheckedText, TextCheck, Wording, revise_text_pipeline
from ebaml.local.fact_types import Change
from tests.unit.ebaml.llm.conftest import drive

GLUCOSE = Change("Glucose", "138", "[59, 61.5)", 1.0, 0)
CHECK = TextCheck('{"is_optimal": true}', ["Glucose"], [[GLUCOSE]])
WORDING = Wording("guidance", 5, None, "English", None)
VAGUE = "Glucose would have to be lowered from 138."
CLEAR = "Glucose would have to go from 138 to between 59 and 61.5."
ADDED = "The exact values that this text leaves out: Glucose from 138 to a value from 59 to just below 61.5."


def _reply(text: str) -> baml_sdk.Counted:
    return baml_sdk.Counted(text=text, usage=baml_sdk.TokenUsage(input_tokens=3, output_tokens=5, samples=[]))


def _revise(
    text: str,
    reply: baml_sdk.Counted | Exception,
    check: TextCheck = CHECK,
) -> tuple[CheckedText, list[SDKCall]]:
    steps: list[Step] = []
    result = drive(revise_text_pipeline(text, check, WORDING), lambda _step: reply, steps)
    return result, [step for step in steps if isinstance(step, SDKCall)]


def test_a_text_with_every_target_needs_no_second_request() -> None:
    assert _revise(CLEAR, _reply("unused")) == (CheckedText(CLEAR), [])


def test_the_revision_names_each_problem_and_its_text_replaces_the_first_one() -> None:
    draft = f"{VAGUE} The is_optimal is true."
    with capture_logs() as logs:
        result, (call,) = _revise(draft, _reply(CLEAR))
    assert result == CheckedText(CLEAR, input_tokens=3, output_tokens=5)
    assert call.name == "revise_local"
    assert call.arguments == {
        "facts": CHECK.facts,
        "text": draft,
        "corrections": [
            (
                "Say that the input Glucose moves from 138 to a value from 59 to just below 61.5, and give each number"
                " of the target."
            ),
            (
                'Say in plain words what the key "is_optimal" of the facts means, and leave out the key, because the'
                " reader does not see the facts."
            ),
        ],
        "audience_guidance": "guidance",
        "num_sentences": 5,
        "opts": None,
        "language": "English",
        "model": None,
    }
    assert logs == [{"event": "explanation_revised", "corrections": 2, "log_level": "info"}]


def test_python_adds_a_target_that_the_revision_leaves_out_too() -> None:
    with capture_logs() as logs:
        result, _ = _revise(VAGUE, _reply("Lower Glucose a lot."))
    assert result == CheckedText(f"Lower Glucose a lot.\n\n{ADDED}", (GLUCOSE,), 3, 5)
    assert logs[-1] == {"event": "targets_added", "features": ["Glucose"], "log_level": "warning"}


@pytest.mark.parametrize("worse", ["", "  ", "The is_optimal and Glucose change."])
def test_a_revision_that_is_empty_or_worse_does_not_replace_the_text(worse: str) -> None:
    result, _ = _revise(VAGUE, _reply(worse))
    assert result.text == f"{VAGUE}\n\n{ADDED}"
    assert (result.input_tokens, result.output_tokens) == (3, 5)


@pytest.mark.parametrize("error", [RateLimitedError("full"), BamlError("cut off", class_name="ai.errors.Refusal")])
def test_a_revision_that_fails_keeps_the_explanation_and_adds_the_targets(error: Exception) -> None:
    with capture_logs() as logs:
        result, _ = _revise(VAGUE, error)
    assert result == CheckedText(f"{VAGUE}\n\n{ADDED}", (GLUCOSE,))
    assert {"event": "revision_failed", "error": type(error).__name__, "log_level": "warning"} in logs


def test_the_check_of_a_translation_reaches_the_added_text() -> None:
    check = TextCheck(CHECK.facts, CHECK.feature_names, [[GLUCOSE], [GLUCOSE]], translated=True)
    result, _ = _revise("Glukose senken.", _reply("Glukose senken."), check)
    line = "Glucose: 138 \u2192 [59, 61.5)"
    assert result.text == f"Glukose senken.\n\n(1) {line}\n(2) {line}"
    assert result.added_changes == (GLUCOSE, GLUCOSE)
