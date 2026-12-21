"""Tests for the requests of the description functions."""

import attrs
import pytest

from ebaml.core.exceptions import InvalidSettingError
from ebaml.llm.options import GraphOptions, PromptOptions
from ebaml.llm.requests import DescribeEBMRequest, DescribeGraphRequest, ExplainInstanceRequest
from ebaml.local.fact_types import LocalOptions
from tests.unit.ebaml.conftest import fake_model

OPTION_NAMES = {"graph", "prompt", "local", "model", "language"}


@pytest.mark.parametrize("request_class", [DescribeGraphRequest, DescribeEBMRequest, ExplainInstanceRequest])
def test_option_fields_are_keyword_only(request_class: type) -> None:
    # an option set has no natural place in a positional list, so a call must name it
    kw_only = {field.name: field.kw_only for field in attrs.fields(request_class) if field.name in OPTION_NAMES}
    assert kw_only
    assert all(kw_only.values())


def test_describe_graph_request_defaults() -> None:
    request = DescribeGraphRequest(fake_model(), 3)
    assert (request.num_sentences, request.graph, request.prompt, request.model) == (
        7,
        GraphOptions(),
        PromptOptions(),
        None,
    )


def test_describe_ebm_request_defaults() -> None:
    request = DescribeEBMRequest(fake_model())
    assert (request.num_sentences, request.max_concurrency, request.graph, request.prompt, request.model) == (
        30,
        8,
        GraphOptions(),
        PromptOptions(),
        None,
    )


def test_explain_instance_request_defaults() -> None:
    request = ExplainInstanceRequest(fake_model(), {}, "global")
    assert (
        request.audience,
        request.num_sentences,
        request.language,
        request.local,
        request.prompt,
        request.model,
    ) == (
        "layperson",
        5,
        "English",
        LocalOptions(),
        PromptOptions(),
        None,
    )


def test_the_concurrency_variable_is_the_default_of_a_request_that_sets_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EBAML_MAX_CONCURRENCY", "3")
    assert DescribeEBMRequest(fake_model()).max_concurrency == 3


def test_the_concurrency_of_a_request_wins_over_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EBAML_MAX_CONCURRENCY", "3")
    assert DescribeEBMRequest(fake_model(), max_concurrency=5).max_concurrency == 5


def test_a_request_reads_the_variable_when_it_is_built_and_not_when_the_module_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DescribeEBMRequest(fake_model()).max_concurrency == 8
    monkeypatch.setenv("EBAML_MAX_CONCURRENCY", "2")
    assert DescribeEBMRequest(fake_model()).max_concurrency == 2


def test_an_invalid_concurrency_variable_fails_when_the_request_is_built(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EBAML_MAX_CONCURRENCY", "0")
    with pytest.raises(InvalidSettingError, match="EBAML_MAX_CONCURRENCY"):
        DescribeEBMRequest(fake_model())


def test_the_progress_variable_is_the_default_of_a_request_that_sets_none(monkeypatch: pytest.MonkeyPatch) -> None:
    assert DescribeEBMRequest(fake_model()).progress_bar is False
    monkeypatch.setenv("EBAML_PROGRESS", "on")
    assert DescribeEBMRequest(fake_model()).progress_bar is True


def test_the_progress_bar_of_a_request_wins_over_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EBAML_PROGRESS", "on")
    assert DescribeEBMRequest(fake_model(), progress_bar=False).progress_bar is False
    monkeypatch.setenv("EBAML_PROGRESS", "off")
    assert DescribeEBMRequest(fake_model(), progress_bar=True).progress_bar is True
