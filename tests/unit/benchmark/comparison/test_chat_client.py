"""Tests of the client for the LLM that the suites use, against a local server."""

from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from benchmark.comparison import chat_client
from benchmark.comparison.authorization import Permission, UnplannedCostError
from benchmark.comparison.chat_client import (
    ATTEMPTS,
    FAILED_TURN,
    TOKEN_LIMITS,
    NoReplyError,
    OutOfTokensError,
    answered,
    ask,
    cached_text,
)
from benchmark.comparison.evidence import Evidence
from benchmark.comparison.provenance import ROOT

from tests.conftest import FakeLLM, Reply
from tests.unit.benchmark.comparison.test_plans import PLAN

MESSAGES = [{"role": "user", "content": "Which class?"}]
CUT = Reply(text="", finish_reason="length")
RIGHT = Reply(text="class 1")


@pytest.fixture
def serve(fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[Sequence[Reply]], FakeLLM]:
    """Script the replies of the provider, with no wait between two requests.

    Returns
    -------
    Callable[[Sequence[Reply]], FakeLLM]
        A function that takes the replies in order, and gives the server that records the requests.

    """
    monkeypatch.setattr(chat_client, "BASE_URL", fake_llm.base_url)
    monkeypatch.setattr(chat_client, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(chat_client, "SECONDS_BETWEEN_REQUESTS", 0)
    monkeypatch.setattr(chat_client, "FIRST_WAIT_SECONDS", 0)
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused")

    def script(replies: Sequence[Reply]) -> FakeLLM:
        remaining = iter(replies)
        fake_llm.handler = lambda _request: next(remaining)
        return fake_llm

    return script


def test_a_reply_that_reaches_the_first_token_limit_gets_a_larger_one(
    serve: Callable[[Sequence[Reply]], FakeLLM],
) -> None:
    server = serve([CUT, RIGHT])
    assert ask("a-model:free", MESSAGES) == "class 1"
    assert [request.body["max_tokens"] for request in server.requests] == list(TOKEN_LIMITS)


def test_a_reply_that_reaches_every_token_limit_is_no_silent_failure(
    serve: Callable[[Sequence[Reply]], FakeLLM],
) -> None:
    serve([CUT] * len(TOKEN_LIMITS))
    with pytest.raises(OutOfTokensError):
        ask("a-model:free", MESSAGES)


def test_a_reply_that_did_not_fit_gets_no_second_chance_in_the_next_attempt(
    serve: Callable[[Sequence[Reply]], FakeLLM],
) -> None:
    server = serve([*([CUT] * len(TOKEN_LIMITS)), RIGHT])
    for _attempt in range(2):
        with pytest.raises(OutOfTokensError):
            ask("a-model:free", MESSAGES)
    assert len(server.requests) == len(TOKEN_LIMITS)


def test_a_rate_limit_is_tried_again(serve: Callable[[Sequence[Reply]], FakeLLM]) -> None:
    serve([Reply(status=429), RIGHT])
    assert ask("a-model:free", MESSAGES) == "class 1"


def test_a_provider_that_never_answers_is_an_error(serve: Callable[[Sequence[Reply]], FakeLLM]) -> None:
    serve([Reply(status=429)] * ATTEMPTS)
    with pytest.raises(NoReplyError):
        ask("a-model:free", MESSAGES)


def test_a_second_equal_request_reads_the_cache(serve: Callable[[Sequence[Reply]], FakeLLM]) -> None:
    server = serve([RIGHT])
    assert [ask("a-model:free", MESSAGES), ask("a-model:free", MESSAGES)] == ["class 1", "class 1"]
    assert len(server.requests) == 1


def test_a_changed_source_makes_the_text_again(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # a rerun after a change of a prompt scored the words of the old prompt
    monkeypatch.setattr(chat_client, "CACHE_DIR", tmp_path / "replies")
    monkeypatch.setattr(chat_client, "SECONDS_BETWEEN_REQUESTS", 0)
    prompt = tmp_path / "package" / "prompt.baml"
    prompt.parent.mkdir()
    texts = iter(["old words", "new words"])

    def words() -> str:
        return cached_text("advice", lambda: next(texts), model="m:free", sources=[prompt.parent])

    prompt.write_text("old prompt")
    assert [words(), words()] == ["old words", "old words"]
    prompt.write_text("new prompt")
    assert words() == "new words"


def test_a_chat_turn_that_failed_is_no_answer() -> None:
    # the chat prints the rate limit and ends with the exit code 0
    with pytest.raises(NoReplyError, match="RateLimited"):
        answered(f"you> \n{FAILED_TURN} RateLimited\n")
    assert answered("you> \nANSWER: 3\n") == "you> \nANSWER: 3\n"


def test_the_words_of_a_failed_turn_are_those_of_the_chat() -> None:
    assert FAILED_TURN in (ROOT / "baml_src" / "mcp_agent.baml").read_text()


def test_a_model_that_costs_money_gets_no_request_without_a_plan(serve: Callable[[Sequence[Reply]], FakeLLM]) -> None:
    server = serve([RIGHT])
    with pytest.raises(UnplannedCostError):
        ask("lab/writer", MESSAGES)
    with pytest.raises(UnplannedCostError):
        cached_text("words", lambda: "a request", model="lab/writer")
    assert not server.requests


def test_a_planned_run_uses_one_provider_and_records_who_answered(
    serve: Callable[[Sequence[Reply]], FakeLLM],
) -> None:
    server = serve([RIGHT])
    evidence = Evidence()
    chat_client.begin_run(evidence, Permission("plan", "", PLAN))
    try:
        ask("lab/writer", MESSAGES)
    finally:
        chat_client.begin_run(Evidence())
    assert server.requests[0].body["provider"] == {"only": ["lab"], "allow_fallbacks": False}
    assert evidence.served.total() == 1
