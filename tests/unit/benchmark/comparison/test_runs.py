"""Tests of the log of the runs with an LLM: no run can vanish."""

from pathlib import Path
from unittest import mock

import msgspec
import pytest
from benchmark.comparison import command, runs
from benchmark.comparison.command import PLAN_SUITES
from benchmark.comparison.evidence import replies_path, write_replies
from benchmark.comparison.jobs import RESULTS_DIR
from benchmark.comparison.runs import HEADLINES, Event, read_log


@pytest.fixture
def results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Send the log and the results to an empty directory.

    Returns
    -------
    Path
        The directory.

    """
    monkeypatch.setattr(command, "RESULTS_DIR", tmp_path)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    return tmp_path


def _write(directory: Path) -> None:
    (directory / "advice.json").write_bytes(msgspec.json.encode({"summaries": []}))
    write_replies(replies_path(directory, "advice"), {"key": "text"})


def test_a_finished_run_keeps_its_result_after_the_next_run(results: Path) -> None:
    for _ in range(2):
        _write(results)
        runs.finish(results, runs.start(results, "advice"), {"lab/model @ lab": 3}, {"lab/model input": 9})
    events = read_log(results)
    assert [event.event for event in events] == [Event.STARTED, Event.FINISHED] * 2
    assert events[0].run == events[1].run != events[3].run
    assert events[1].served == {"lab/model @ lab": 3}
    assert all((results / event.kept).is_file() for event in events if event.kept)


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_a_run_that_somebody_stops_leaves_a_trace(
    results: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: type[BaseException],
) -> None:
    def stop(**_options: object) -> None:
        raise error

    monkeypatch.setattr("benchmark.comparison.advice.run", stop)
    monkeypatch.setattr(command, "check_sdk", mock.create_autospec(command.check_sdk))
    with pytest.raises(error):
        command.run("advice")
    assert [(event.event, event.error) for event in read_log(results)] == [
        (Event.STARTED, ""),
        (Event.FAILED, error.__name__),
    ]


def test_a_run_of_github_names_its_address(results: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    values = {"ACTIONS": "true", "SERVER_URL": "https://github.com", "REPOSITORY": "a/b", "RUN_ID": "7"}
    for name, value in values.items():
        monkeypatch.setenv(f"GITHUB_{name}", value)
    assert runs.start(results, "advice").workflow == "https://github.com/a/b/actions/runs/7"


def test_the_last_logged_run_of_each_suite_has_the_scores_of_its_result() -> None:
    last = {event.suite: event for event in read_log(RESULTS_DIR) if event.event is Event.FINISHED}
    # the suite of a plan has its one run only after the plan is merged
    assert set(HEADLINES) - set(PLAN_SUITES) <= set(last) <= set(HEADLINES)
    for suite, event in last.items():
        assert runs.headline(suite, (RESULTS_DIR / f"{suite}.json").read_bytes()) == event.headline


def test_a_suite_with_no_main_score_has_no_headline() -> None:
    assert not runs.headline("another", b"{}")
