"""Tests of the client for the LLM that the suites use."""

import types
from collections.abc import Callable
from pathlib import Path

import pytest
from benchmark.comparison import chat_client
from benchmark.comparison.chat_client import TOKEN_LIMITS, OutOfTokensError, ask, cached_text

MESSAGES = [{"role": "user", "content": "Which class?"}]


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[list[tuple[str, str]]], list[int]]:
    """Script the replies of the provider.

    Returns
    -------
    Callable[[list[tuple[str, str]]], list[int]]
        A function that takes the finish reason and the text of each reply. It gives the list that records the token
        limit of each request.

    """

    def script(replies: list[tuple[str, str]]) -> list[int]:
        limits: list[int] = []

        def create(*, max_tokens: int, **_options: str | float | list[dict[str, str]]) -> types.SimpleNamespace:
            reason, text = replies[len(limits)]
            limits.append(max_tokens)
            message = types.SimpleNamespace(content=text)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(finish_reason=reason, message=message)])

        completions = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))

        def client(**_options: str | int) -> types.SimpleNamespace:
            return types.SimpleNamespace(chat=completions)

        monkeypatch.setattr("openai.OpenAI", client)
        monkeypatch.setattr(chat_client, "CACHE_DIR", tmp_path)
        monkeypatch.setattr(chat_client, "SECONDS_BETWEEN_REQUESTS", 0)
        monkeypatch.setenv("OPENROUTER_API_KEY", "unused")
        return limits

    return script


def test_a_reply_that_reaches_the_first_token_limit_gets_a_larger_one(
    serve: Callable[[list[tuple[str, str]]], list[int]],
) -> None:
    limits = serve([("length", ""), ("stop", "class 1")])
    assert ask("a-model", MESSAGES) == "class 1"
    assert limits == list(TOKEN_LIMITS)


def test_a_reply_that_reaches_every_token_limit_is_no_silent_failure(
    serve: Callable[[list[tuple[str, str]]], list[int]],
) -> None:
    serve([("length", "")] * len(TOKEN_LIMITS))
    with pytest.raises(OutOfTokensError):
        ask("a-model", MESSAGES)


def test_a_second_equal_request_reads_the_cache(serve: Callable[[list[tuple[str, str]]], list[int]]) -> None:
    limits = serve([("stop", "class 1")])
    assert [ask("a-model", MESSAGES), ask("a-model", MESSAGES)] == ["class 1", "class 1"]
    assert len(limits) == 1


def test_a_changed_source_makes_the_text_again(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # a rerun after a change of a prompt scored the words of the old prompt
    monkeypatch.setattr(chat_client, "CACHE_DIR", tmp_path / "replies")
    monkeypatch.setattr(chat_client, "SECONDS_BETWEEN_REQUESTS", 0)
    prompt = tmp_path / "package" / "prompt.baml"
    prompt.parent.mkdir()
    texts = iter(["old words", "new words"])

    def words() -> str:
        return cached_text("advice", lambda: next(texts), sources=[prompt.parent])

    prompt.write_text("old prompt")
    assert [words(), words()] == ["old words", "old words"]
    prompt.write_text("new prompt")
    assert words() == "new words"
