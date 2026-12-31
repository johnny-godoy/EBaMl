"""Tests for the saved replies of the LLM behind a result."""

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from benchmark.comparison import chat_client, command, jobs
from benchmark.comparison.evidence import Evidence, MissingReplyError, read_replies, replies_path, write_replies

pytestmark: pytest.MarkDecorator = pytest.mark.usefixtures("cache")
QUESTION = [{"role": "user", "content": "Which class?"}]


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Give each test an empty cache and a run of its own.

    Yields
    ------
    Path
        The directory of the cache.

    """
    monkeypatch.setattr(chat_client, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(chat_client, "SECONDS_BETWEEN_REQUESTS", 0)
    yield tmp_path
    chat_client.begin_run(Evidence())


def test_a_replay_gives_the_replies_of_the_run_and_sends_no_request() -> None:
    run = Evidence()
    chat_client.begin_run(run)
    assert chat_client.cached_text("words", lambda: "The class is 1.", model="m:free") == "The class is 1."

    def request() -> str:
        pytest.fail("a replay sent a request")

    chat_client.begin_run(Evidence(source=run.replies, replay=True))
    assert chat_client.cached_text("words", request, model="m:free") == "The class is 1."
    assert chat_client.run_replies() == {"words": "The class is 1."}


def test_a_reply_from_the_cache_is_part_of_the_evidence() -> None:
    chat_client.cached_text("words", lambda: "text", model="m:free")
    chat_client.begin_run(Evidence())
    chat_client.cached_text("words", lambda: "other", model="m:free")
    assert chat_client.run_replies() == {"words": "text"}


def test_a_replay_with_a_changed_question_fails() -> None:
    """The evidence belongs to other questions, so it says nothing about this score."""
    chat_client.begin_run(Evidence(source={"another request": "1"}, replay=True))
    with pytest.raises(MissingReplyError, match="Run the suite again"):
        chat_client.ask("model", QUESTION)


def test_a_replay_repeats_a_request_that_ended_at_the_token_limit(tmp_path: Path) -> None:
    probe = Evidence(source={}, replay=True)
    chat_client.begin_run(probe)
    with pytest.raises(MissingReplyError) as missing:
        chat_client.ask("model", QUESTION)
    key = str(missing.value).split("'")[1]
    write_replies(tmp_path / "suite.json", {key: None})
    chat_client.begin_run(Evidence(source=read_replies(tmp_path / "suite.json"), replay=True))
    with pytest.raises(chat_client.OutOfTokensError):
        chat_client.ask("model", QUESTION)


def test_a_result_is_written_with_its_replies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "RESULTS_DIR", tmp_path)
    (tmp_path / jobs.PENDING_FILE).write_bytes(b"{}")
    jobs.write_results("advice", [], replies={"b": "2", "a": None})
    assert list(read_replies(replies_path(tmp_path, "advice")).items()) == [("a", None), ("b", "2")]


def test_the_command_replays_the_saved_replies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_replies(replies_path(tmp_path, "advice"), {"words": "text"})
    monkeypatch.setattr(command, "RESULTS_DIR", tmp_path)
    seen: list[str] = []

    class Suite:
        """A suite that reads one reply."""

        @staticmethod
        def run(*, workers: int, progress: bool) -> None:
            """Read the reply."""
            del workers, progress
            seen.append(chat_client.cached_text("words", lambda: "a request", model="m:free"))

    monkeypatch.setitem(sys.modules, command.MODULES["advice"], Suite)
    command.run("advice", replay=True)
    assert seen == ["text"]


def test_another_model_does_not_reuse_the_text_of_the_first() -> None:
    """A run on a paid model took the texts of the free one, and the result named the paid model."""
    texts = [
        chat_client.cached_text("words", lambda name=name: name, model=name)
        for name in ("lab/model:free", "lab/other:free")
    ]
    assert texts == ["lab/model:free", "lab/other:free"]
