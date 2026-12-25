"""The path of ``explain_instance``: exact facts from the EBM, three prompts, three replies."""

import re

import attrs
import msgspec
import pytest
import structlog.testing

from ebaml import (
    Audience,
    DataScientist,
    ExplainInstanceRequest,
    Layperson,
    ModelOptions,
    explain_instance,
    facts_to_texts,
)
from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.local.text_checks import target_in_words
from tests.conftest import FakeLLM, RecordedRequest, Reply
from tests.docs.conftest import training_data
from tests.unit.ebaml.conftest import PandasFrame

INSTANCE = {"age": 20.0, "fare": 50.0, "siblings": 1.0}
GLOBAL_TEXT = "GLOBAL-EXPLANATION-OF-THE-TESTS"
# the opening words of the question of each explanation
QUESTION_KEYS = {
    "counterfactual": "what would have to change for the prediction to be different",
    "sufficient_reason": "which inputs are enough to settle the prediction",
    "completions": "how certain the outcome is as the inputs become known",
}


def _which(request: RecordedRequest) -> str:
    (name,) = (name for name, words in QUESTION_KEYS.items() if words in request.prompt)
    return name


def _full_answer(request: RecordedRequest) -> Reply:
    """Answer with the name of the explanation and the target of each change, so that no text needs a revision.

    Returns
    -------
    Reply
        The reply.

    """
    targets = re.findall(r'"to": "([^"]+)"', request.prompt)
    return Reply(text=" ".join([f"text of the {_which(request)}", *targets]))


def _request(
    ebm: ExplainableBoostingClassifier,
    model: ModelOptions,
    *,
    audience: Audience | str = "layperson",
    language: str = "English",
    num_sentences: int = 5,
) -> ExplainInstanceRequest:
    return ExplainInstanceRequest(
        ebm,
        INSTANCE,
        GLOBAL_TEXT,
        model=model,
        audience=audience,
        language=language,
        num_sentences=num_sentences,
    )


def test_three_independent_requests_go_out_and_each_one_carries_the_global_explanation(
    binary_data_and_model: tuple[PandasFrame, ExplainableBoostingClassifier],
    llm_model: ModelOptions,
    fake_llm: FakeLLM,
) -> None:
    _, ebm = binary_data_and_model
    fake_llm.handler = _full_answer
    explain_instance(_request(ebm, llm_model))
    assert sorted(_which(request) for request in fake_llm.requests) == sorted(QUESTION_KEYS)
    assert all(GLOBAL_TEXT in prompt for prompt in fake_llm.prompts)
    assert {request.turns for request in fake_llm.requests} == {1}


def test_each_reply_lands_in_the_field_of_its_explanation(
    binary_data_and_model: tuple[PandasFrame, ExplainableBoostingClassifier],
    llm_model: ModelOptions,
    fake_llm: FakeLLM,
) -> None:
    _, ebm = binary_data_and_model
    fake_llm.handler = _full_answer
    explanation = explain_instance(_request(ebm, llm_model))
    assert explanation.counterfactual.startswith("text of the counterfactual")
    assert explanation.sufficient_reason == "text of the sufficient_reason"
    assert explanation.completions == "text of the completions"


def test_the_facts_in_the_prompts_are_the_facts_that_python_computed(
    binary_data_and_model: tuple[PandasFrame, ExplainableBoostingClassifier],
    llm_model: ModelOptions,
    fake_llm: FakeLLM,
) -> None:
    _, ebm = binary_data_and_model
    fake_llm.handler = _full_answer
    explanation = explain_instance(_request(ebm, llm_model))
    texts = facts_to_texts(explanation.facts, Layperson())
    by_name = {_which(request): request.prompt for request in fake_llm.requests}
    for name in QUESTION_KEYS:
        fact = msgspec.json.decode(getattr(texts, name))
        for key in fact:
            assert f'"{key}"' in by_name[name], f"the key {key!r} of the {name} facts is missing from its prompt"
    for prompt in by_name.values():
        assert f'"predicted_class": {explanation.facts.prediction.decision}' in prompt


@pytest.mark.parametrize("audience", [Layperson(), DataScientist()], ids=["layperson", "data_scientist"])
def test_the_prompt_holds_the_guidance_of_the_audience(
    binary_data_and_model: tuple[PandasFrame, ExplainableBoostingClassifier],
    llm_model: ModelOptions,
    fake_llm: FakeLLM,
    audience: Layperson | DataScientist,
) -> None:
    _, ebm = binary_data_and_model
    explain_instance(_request(ebm, llm_model, audience=audience))
    assert all(audience.guidance() in prompt for prompt in fake_llm.prompts)


def test_the_language_and_the_length_reach_the_prompts(
    binary_data_and_model: tuple[PandasFrame, ExplainableBoostingClassifier],
    llm_model: ModelOptions,
    fake_llm: FakeLLM,
) -> None:
    _, ebm = binary_data_and_model
    explain_instance(_request(ebm, llm_model, language="Spanish", num_sentences=2))
    assert all("Spanish" in prompt for prompt in fake_llm.prompts)
    assert all("at most 2 sentences" in prompt for prompt in fake_llm.prompts)


def test_a_model_with_an_interaction_is_explained_with_its_pair_term(
    llm_model: ModelOptions,
    fake_llm: FakeLLM,
) -> None:
    features, target = training_data()
    ebm = ExplainableBoostingClassifier(interactions=2, random_state=0).fit(features, target)
    assert any(" & " in name for name in ebm.term_names_), "the fit must hold an interaction term"
    fake_llm.handler = _full_answer
    explain_instance(_request(ebm, llm_model))
    assert len(fake_llm.requests) == 3


def test_a_text_that_leaves_out_a_target_goes_back_once_and_then_gets_the_computed_value(
    binary_data_and_model: tuple[PandasFrame, ExplainableBoostingClassifier],
    llm_model: ModelOptions,
    fake_llm: FakeLLM,
) -> None:
    """Bug: a text said that an input had to be lowered, and it did not say how far."""
    _, ebm = binary_data_and_model
    fake_llm.handler = lambda _request: Reply(text="Change it a lot.")
    explanation = explain_instance(_request(ebm, llm_model))
    revision = fake_llm.requests[-1].prompt
    (change,) = explanation.facts.counterfactuals[0].changes
    assert len(fake_llm.requests) == 4
    assert "<draft>\nChange it a lot.\n</draft>" in revision
    assert f"moves from {change.from_value} to {target_in_words(change.to_value)}" in revision
    assert explanation.added_changes == (change,)
    assert explanation.counterfactual.startswith("Change it a lot.\n\nThe exact values that this text leaves out: ")


def test_the_usage_of_the_replies_is_logged(
    binary_data_and_model: tuple[PandasFrame, ExplainableBoostingClassifier],
    llm_model: ModelOptions,
    fake_llm: FakeLLM,
) -> None:
    _, ebm = binary_data_and_model
    fake_llm.handler = lambda request: attrs.evolve(_full_answer(request), usage=(7, 5))
    with structlog.testing.capture_logs() as events:
        explain_instance(_request(ebm, llm_model))
    (usage,) = (event for event in events if event["event"] == "usage")
    assert usage["what"] == "explain_instance"
    assert usage["input_tokens"] == 3 * 7
    assert usage["output_tokens"] == 3 * 5
