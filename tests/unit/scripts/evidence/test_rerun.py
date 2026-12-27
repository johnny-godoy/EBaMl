"""Tests for the comparison of a second run with the committed result."""

from collections.abc import Callable
from pathlib import Path

import msgspec
import pytest
from scripts.evidence import rerun

from tests.unit.scripts.conftest import GitRunner


def test_an_invented_score_differs_from_the_second_run() -> None:
    committed: rerun.Value = [{"method": "ebaml", "solved": 50}, {"method": "gam-coach", "solved": 0}]
    again: rerun.Value = [{"method": "ebaml", "solved": 50}, {"method": "gam-coach", "solved": 50}]
    assert rerun.differences(committed, again) == ["[1].solved: committed 0, second run 50"]


def test_the_time_and_the_unstable_methods_do_not_count() -> None:
    committed: rerun.Value = [{"method": "ebaml", "median_seconds": 1.0}, {"method": "dice-genetic", "solved": 47}]
    again: rerun.Value = [{"method": "ebaml", "median_seconds": 9.0}, {"method": "dice-genetic", "solved": 46}]
    assert not rerun.differences(committed, again)


@pytest.mark.parametrize(
    ("scenario", "dataset", "method", "checked"),
    [
        ("one-plan", "adult", "ebaml-robust", True),
        ("one-plan", "taiwan", "ebaml-robust", False),
        ("five-plans", "adult", "ebaml-robust-shortcut", False),
        ("five-plans", "taiwan", "ebaml", True),
    ],
)
def test_only_the_robust_rows_that_reach_the_time_limit_do_not_count(
    scenario: str,
    dataset: str,
    method: str,
    *,
    checked: bool,
) -> None:
    committed: rerun.Value = {"scenario": scenario, "dataset": dataset, "method": method, "solved": 74}
    again: rerun.Value = {"scenario": scenario, "dataset": dataset, "method": method, "solved": 95}
    assert bool(rerun.differences(committed, again)) is checked


@pytest.mark.parametrize(
    ("committed", "again", "same"),
    [
        (0.12345, 0.12346, True),
        (0.1234, 0.1235, False),
        (None, 0.5, False),
        ("a", "b", False),
        ([1], [1, 2], False),
        ({"a": 1}, {"b": 1}, False),
    ],
)
def test_two_values_agree_up_to_the_rounding(committed: rerun.Value, again: rerun.Value, *, same: bool) -> None:
    assert (rerun.differences(committed, again) == []) is same


def test_the_command_compares_with_the_committed_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_repo: Callable[[Path], Path],
    git: GitRunner,
) -> None:
    root = make_repo(tmp_path / "repo")
    result = root / "suite.json"
    result.write_bytes(msgspec.json.encode([{"solved": 3}]))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "result")
    monkeypatch.setattr(rerun, "ROOT", root)
    monkeypatch.setattr(rerun, "RESULTS_DIR", root)
    assert rerun.main(["suite", "--directory", str(root)]) == 0
    result.write_bytes(msgspec.json.encode([{"solved": 4}]))
    assert rerun.main(["suite", "--directory", str(root)]) == 1
