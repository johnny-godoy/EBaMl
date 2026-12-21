"""The ``EBAML_*`` variables that choose the model, the retries and the timeout, through the real BAML runtime.

Each test starts a local server, points a variable at it, and reads what the server received.
"""

import asyncio
import time

import pytest

from ebaml import (
    APIKeyRejectedError,
    DescribeEBMRequest,
    DescribeGraphRequest,
    InvalidSettingError,
    ModelOptions,
    OptionRangeError,
    ProviderUnreachableError,
    describe_ebm,
    describe_ebm_async,
    describe_graph,
)
from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from tests.conftest import FakeLLM, Reply
from tests.integration.test_async_pipeline import InFlight
from tests.unit.ebaml.conftest import PandasFrame

GRAPH_TURNS = 3
Fitted = tuple[PandasFrame, ExplainableBoostingClassifier]


def _describe(ebm: ExplainableBoostingClassifier, model: ModelOptions | str | None = None) -> str:
    return describe_graph(DescribeGraphRequest(ebm, feature_index=0, model=model, num_sentences=2))


@pytest.fixture
def server_model(llm_model: ModelOptions, monkeypatch: pytest.MonkeyPatch) -> ModelOptions:
    """Name the local server and its model in the variables, and clear the settings that a test sets itself.

    Returns
    -------
    ModelOptions
        The model that the variables name, as options.

    """
    for name in ("EBAML_MAX_RETRIES", "EBAML_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EBAML_MODEL", f"{llm_model.provider}/{llm_model.model}")
    monkeypatch.setenv("EBAML_BASE_URL", str(llm_model.base_url))
    return llm_model


def test_a_call_with_no_model_sends_its_requests_to_the_model_of_the_variables(
    binary_data_and_model: Fitted,
    server_model: ModelOptions,
    fake_llm: FakeLLM,
) -> None:
    _, ebm = binary_data_and_model
    assert _describe(ebm) == "A fake reply."
    assert len(fake_llm.requests) == GRAPH_TURNS
    assert {request.body["model"] for request in fake_llm.requests} == {server_model.model}


def test_a_model_of_the_call_wins_over_the_variables(
    binary_data_and_model: Fitted,
    server_model: ModelOptions,
    fake_llm: FakeLLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ebm = binary_data_and_model
    monkeypatch.setenv("EBAML_MODEL", "openai-generic/the-model-of-the-variable")
    monkeypatch.setenv("EBAML_BASE_URL", "http://127.0.0.1:1/v1")
    _describe(ebm, server_model)
    assert {request.body["model"] for request in fake_llm.requests} == {server_model.model}


@pytest.mark.usefixtures("server_model")
def test_the_base_url_alone_moves_the_default_model_to_that_address(
    binary_data_and_model: Fitted,
    fake_llm: FakeLLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ebm = binary_data_and_model
    monkeypatch.delenv("EBAML_MODEL")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-key-of-the-tests")
    _describe(ebm)
    assert {request.body["model"] for request in fake_llm.requests} == {"openrouter/free"}
    assert all(request.headers["authorization"] == "Bearer fake-key-of-the-tests" for request in fake_llm.requests)


@pytest.mark.usefixtures("server_model")
def test_a_model_that_is_not_provider_and_model_fails_before_any_request(
    binary_data_and_model: Fitted,
    fake_llm: FakeLLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ebm = binary_data_and_model
    monkeypatch.setenv("EBAML_MODEL", "just-a-model")
    with pytest.raises(InvalidSettingError, match="EBAML_MODEL"):
        _describe(ebm)
    assert fake_llm.requests == []


@pytest.mark.usefixtures("server_model")
def test_a_provider_that_baml_does_not_know_fails_before_any_request(
    binary_data_and_model: Fitted,
    fake_llm: FakeLLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ebm = binary_data_and_model
    monkeypatch.setenv("EBAML_MODEL", "no-such-provider/model")
    with pytest.raises(ValueError, match="no-such-provider"):
        _describe(ebm)
    assert fake_llm.requests == []


@pytest.mark.parametrize(("retries", "requests"), [("0", 1), ("1", 2), ("4", 5)])
@pytest.mark.usefixtures("server_model")
def test_the_retry_variable_sets_the_requests_after_the_first_one(
    binary_data_and_model: Fitted,
    fake_llm: FakeLLM,
    monkeypatch: pytest.MonkeyPatch,
    *,
    retries: str,
    requests: int,
) -> None:
    _, ebm = binary_data_and_model
    monkeypatch.setenv("EBAML_MAX_RETRIES", retries)
    fake_llm.handler = lambda _request: Reply(status=503)
    with pytest.raises(ProviderUnreachableError):
        _describe(ebm)
    assert len(fake_llm.requests) == requests


@pytest.mark.usefixtures("server_model")
def test_a_server_that_fails_once_recovers_with_one_retry(
    binary_data_and_model: Fitted,
    fake_llm: FakeLLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ebm = binary_data_and_model
    monkeypatch.setenv("EBAML_MAX_RETRIES", "1")
    fake_llm.handler = lambda _request: Reply(status=503) if len(fake_llm.requests) == 1 else Reply(text="The graph.")
    assert _describe(ebm) == "The graph."


def test_the_retries_of_the_model_win_over_the_variable(
    binary_data_and_model: Fitted,
    server_model: ModelOptions,
    fake_llm: FakeLLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ebm = binary_data_and_model
    monkeypatch.setenv("EBAML_MAX_RETRIES", "4")
    fake_llm.handler = lambda _request: Reply(status=503)
    model = ModelOptions(
        server_model.provider,
        server_model.model,
        api_key_env=server_model.api_key_env,
        base_url=server_model.base_url,
        max_retries=0,
    )
    with pytest.raises(ProviderUnreachableError):
        _describe(ebm, model)
    assert len(fake_llm.requests) == 1


def test_the_retries_of_the_model_apply_with_no_variable(
    binary_data_and_model: Fitted,
    llm_model: ModelOptions,
    fake_llm: FakeLLM,
) -> None:
    _, ebm = binary_data_and_model
    fake_llm.handler = lambda _request: Reply(status=503)
    model = ModelOptions(
        llm_model.provider,
        llm_model.model,
        api_key_env=llm_model.api_key_env,
        base_url=llm_model.base_url,
        max_retries=1,
    )
    with pytest.raises(ProviderUnreachableError):
        _describe(ebm, model)
    assert len(fake_llm.requests) == 2


@pytest.mark.usefixtures("server_model")
def test_a_rejected_key_is_still_not_retried_with_many_retries(
    binary_data_and_model: Fitted,
    fake_llm: FakeLLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ebm = binary_data_and_model
    monkeypatch.setenv("EBAML_MAX_RETRIES", "4")
    fake_llm.handler = lambda _request: Reply(status=401)
    with pytest.raises(APIKeyRejectedError, match="401"):
        _describe(ebm)
    assert len(fake_llm.requests) == 1


@pytest.mark.usefixtures("server_model")
def test_the_timeout_variable_ends_an_attempt_that_takes_longer(
    binary_data_and_model: Fitted,
    fake_llm: FakeLLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ebm = binary_data_and_model
    monkeypatch.setenv("EBAML_TIMEOUT_SECONDS", "1")
    monkeypatch.setenv("EBAML_MAX_RETRIES", "0")

    def slow(_request: object) -> Reply:
        time.sleep(3)
        return Reply()

    fake_llm.handler = slow
    started = time.monotonic()
    with pytest.raises(ProviderUnreachableError, match="did not finish in time after 1 seconds") as caught:
        _describe(ebm)
    assert "EBAML_TIMEOUT_SECONDS" in str(caught.value)
    assert time.monotonic() - started < 2.9
    assert len(fake_llm.requests) == 1


@pytest.mark.usefixtures("server_model")
def test_a_server_that_is_faster_than_the_timeout_gives_its_reply(
    binary_data_and_model: Fitted,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ebm = binary_data_and_model
    monkeypatch.setenv("EBAML_TIMEOUT_SECONDS", "30")
    assert _describe(ebm) == "A fake reply."


def test_the_model_options_reject_a_negative_retry_count_and_a_timeout_below_one() -> None:
    with pytest.raises(OptionRangeError, match="max_retries"):
        ModelOptions("openai", "m", max_retries=-1)
    with pytest.raises(OptionRangeError, match="timeout_seconds"):
        ModelOptions("openai", "m", timeout_seconds=0)


@pytest.mark.parametrize(("limit", "peak"), [("1", 1), ("2", 2)])
def test_the_concurrency_variable_limits_the_requests_in_flight_of_describe_ebm(
    describe_request: DescribeEBMRequest,
    fake_llm: FakeLLM,
    monkeypatch: pytest.MonkeyPatch,
    limit: str,
    peak: int,
) -> None:
    monkeypatch.setenv("EBAML_MAX_CONCURRENCY", limit)
    handler = InFlight()
    fake_llm.handler = handler
    describe_ebm(DescribeEBMRequest(describe_request.ebm, model=describe_request.model))
    assert handler.peak == peak


def test_the_concurrency_variable_limits_the_requests_in_flight_of_the_async_describe_ebm(
    describe_request: DescribeEBMRequest,
    fake_llm: FakeLLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EBAML_MAX_CONCURRENCY", "1")
    handler = InFlight()
    fake_llm.handler = handler
    asyncio.run(describe_ebm_async(DescribeEBMRequest(describe_request.ebm, model=describe_request.model)))
    assert handler.peak == 1


def test_a_request_with_a_concurrency_of_its_own_ignores_the_variable(
    describe_request: DescribeEBMRequest,
    fake_llm: FakeLLM,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EBAML_MAX_CONCURRENCY", "1")
    handler = InFlight()
    fake_llm.handler = handler
    describe_ebm(DescribeEBMRequest(describe_request.ebm, model=describe_request.model, max_concurrency=2))
    assert handler.peak == 2
