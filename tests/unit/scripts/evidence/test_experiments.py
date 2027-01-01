"""Tests of the check of the log of the LLM runs and of the plans."""

import re
from pathlib import Path

import attrs
import msgspec
import pytest
from benchmark.comparison.plans import PLANS_DIR, plan_digest
from benchmark.comparison.provenance import PROVENANCE_FILE, Provenance
from benchmark.comparison.runs import Event, RunEvent
from scripts.evidence.experiments import history_problems, log_problems, main, problems_of

STARTED = RunEvent("run", Event.STARTED, "advice", "commit", "2026-12-31")
FINISHED: RunEvent = attrs.evolve(STARTED, event=Event.FINISHED, replies="digest", kept="kept.json")


@pytest.fixture
def results(tmp_path: Path) -> Path:
    """Write one result of a suite with an LLM, and its kept copy.

    Returns
    -------
    Path
        The directory of the results.

    """
    made = Provenance("commit", "2026-12-31", {}, "", "", "digest")
    (tmp_path / PROVENANCE_FILE).write_bytes(msgspec.json.encode({"advice": made}))
    (tmp_path / "kept.json").write_bytes(b"{}")
    return tmp_path


def test_the_log_of_the_repository_is_whole() -> None:
    assert main([]) == 0


def test_a_logged_run_cannot_vanish_or_change() -> None:
    assert not history_problems("a\nb\n", "b\na\nc\n", ["x"], ["x", "y"])
    (problem,) = history_problems("a\nb\n", "a\nc\n", [], [])
    assert problem.endswith("Restore this line: b")


def test_a_seen_case_cannot_become_unseen() -> None:
    (problem,) = history_problems("", "", ["x", "y"], ["y"])
    assert "1 cases are missing" in problem


def test_a_result_of_a_logged_run_passes(results: Path) -> None:
    assert not log_problems([STARTED, FINISHED], results)


def test_a_result_that_no_logged_run_gave_fails(results: Path) -> None:
    (problem,) = log_problems([STARTED, attrs.evolve(FINISHED, replies="another")], results)
    assert "no logged run gave the replies" in problem


def test_an_end_with_no_start_or_no_result_fails(results: Path) -> None:
    found = log_problems([attrs.evolve(FINISHED, kept="missing.json")], results)
    assert ["ends with no start" in found[0], "missing.json" in found[1], len(found)] == [True, True, 2]


def test_a_run_from_before_the_log_has_its_result_in_a_commit(results: Path) -> None:
    assert not log_problems([attrs.evolve(FINISHED, kept="abc:results/advice.json")], results)


def test_a_plan_cannot_change_after_its_run(tmp_path: Path) -> None:
    plan = tmp_path / "plan.yml"
    plan.write_bytes((PLANS_DIR / "computed-facts.yml").read_bytes())
    event = attrs.evolve(STARTED, plan="plan", plan_digest=plan_digest(plan))
    assert not problems_of([event], tmp_path, tmp_path)
    plan.write_text(plan.read_text().replace("most_dollars: ", "most_dollars: 1"))
    assert "changed after a run" in problems_of([event], tmp_path, tmp_path)[0]
    plan.unlink()
    assert "plan of a logged run is missing" in problems_of([event], tmp_path, tmp_path)[0]


def test_a_ready_plan_leaves_no_choice_open(tmp_path: Path) -> None:
    text = (PLANS_DIR / "computed-facts.yml").read_text()
    assert "status: ready" in text
    (tmp_path / "plan.yml").write_text(re.sub(r"spread_source: >-\n.*", "spread_source: ''", text))
    assert any("the spread needs its source" in problem for problem in problems_of([], tmp_path, tmp_path))


def test_a_broken_plan_is_a_problem(tmp_path: Path) -> None:
    (tmp_path / "plan.yml").write_text("{}")
    assert problems_of([], tmp_path, tmp_path)
