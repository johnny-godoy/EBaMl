"""Tests of the estimates and of the result files."""

import sys
import time
import tomllib
from pathlib import Path

import msgspec
import pytest
from benchmark.comparison import jobs
from benchmark.comparison.command import MODULES


def test_an_estimate_of_no_values_is_none() -> None:
    assert jobs.estimate([]) is None


def test_the_interval_of_an_estimate_holds_its_mean() -> None:
    found = jobs.estimate([0, 1, 1, 0, 1])
    assert found is not None
    assert found.mean == pytest.approx(0.6)
    assert found.low < 0.6 < found.high
    assert found.count == 5


def test_equal_values_have_an_interval_of_no_width() -> None:
    assert jobs.estimate([2.0, 2.0]) == jobs.Estimate(2.0, 2.0, 2.0, 2)


def test_the_results_file_holds_the_fields_of_each_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "RESULTS_DIR", tmp_path)
    path = jobs.write_results("suite", [jobs.Estimate(0.5, 0.25, 0.75, 4)])
    assert msgspec.json.decode(path.read_bytes()) == [{"mean": 0.5, "low": 0.25, "high": 0.75, "count": 4}]


def test_the_results_of_threads_keep_the_order_of_the_jobs() -> None:
    assert jobs.run_threads(lambda number: number * 2, [3, 1, 2], threads=3, progress=False) == [6, 2, 4]


def test_an_attempt_keeps_the_exception_of_a_method_as_its_result() -> None:
    found = jobs.attempt(lambda: divmod(1, 0))
    assert (found.result, found.error) == (None, "ZeroDivisionError")


@pytest.mark.parametrize("failure", [TypeError, AttributeError, ImportError, NameError])
def test_a_call_that_does_not_fit_the_installed_package_stops_the_suite(failure: type[Exception]) -> None:
    """GAM Coach raised a ``TypeError`` for each person with pulp 4, and the suite counted 0 of 50 as its score."""

    def broken() -> None:
        msg = "got an unexpected keyword argument 'lowBound'"
        raise failure(msg)

    with pytest.raises(jobs.BrokenMethodError, match="lowBound"):
        jobs.attempt(broken)
    assert jobs.attempt(broken, known_failures=(failure,)).error == failure.__name__


def test_a_method_that_refuses_everybody_with_one_error_stops_the_suite() -> None:
    with pytest.raises(jobs.BrokenMethodError, match="coach on german raised ValueError for each of 3 people"):
        jobs.check_refusals("coach on german", ["ValueError"] * 3)


@pytest.mark.parametrize("errors", [[], ["ValueError", ""], ["ValueError", "KeyError"], ["TimeLimitError"] * 2])
def test_a_method_that_fails_for_other_reasons_keeps_its_score(errors: list[str]) -> None:
    jobs.check_refusals("coach on german", errors)


def test_an_attempt_drops_the_console_output_of_a_method(capsys: pytest.CaptureFixture[str]) -> None:
    assert jobs.attempt(lambda: sys.stdout.write("noise")).result == 5
    assert not capsys.readouterr().out


def test_a_method_that_never_ends_is_a_failure_at_the_time_limit() -> None:
    found = jobs.attempt(lambda: time.sleep(60), limit_seconds=0.05)
    assert (found.result, found.error) == (None, "TimeLimitError")
    assert found.seconds < 10


def test_a_new_result_ends_the_work_in_progress_of_its_suite_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(jobs, "RESULTS_DIR", tmp_path)
    waiting = jobs.Pending(title="Descriptions", measured=False, reason="It did not run.")
    (tmp_path / jobs.PENDING_FILE).write_bytes(msgspec.json.encode({"advice": waiting, "descriptions": waiting}))
    jobs.write_results("advice", [])
    assert jobs.read_pending(tmp_path) == {"descriptions": waiting}


def test_a_suite_is_unmeasured_exactly_when_it_has_no_results_file() -> None:
    """A wrong flag makes a report read a file that is missing, or hide a result that exists."""
    unmeasured = {suite for suite, entry in jobs.read_pending().items() if not entry.measured}
    assert unmeasured == {suite for suite in MODULES if not (jobs.RESULTS_DIR / f"{suite}.json").exists()}


def test_pulp_stays_below_the_version_that_breaks_gam_coach() -> None:
    """With pulp 4, each call of gamcoach 0.1.4 raises a ``TypeError``, and GAM Coach scores 0 of 50."""
    lock = tomllib.loads((jobs.RESULTS_DIR.parents[2] / "uv.lock").read_text(encoding="utf-8"))
    versions = {package["name"]: package.get("version", "") for package in lock["package"]}
    assert int(versions["pulp"].split(".")[0]) < 3
