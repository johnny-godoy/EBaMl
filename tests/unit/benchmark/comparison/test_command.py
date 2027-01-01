"""Tests of the command of the comparison."""

import sys
import types
from collections.abc import Collection
from pathlib import Path
from typing import get_args
from unittest import mock

import attrs
import msgspec
import pytest
from benchmark.comparison import command, jobs
from benchmark.comparison.authorization import Permission
from benchmark.comparison.cases import add_seen
from benchmark.comparison.command import MODULES, OFFLINE_SUITES, PLAN_SUITES, Suite
from benchmark.comparison.confirmation import Outcome
from benchmark.comparison.plans import Plan
from benchmark.comparison.provenance import SOURCES, StaleSDKError
from benchmark.comparison.runs import Event, read_log

from tests.unit.benchmark.comparison.test_plans import PLAN


def test_each_suite_that_the_command_accepts_has_a_module() -> None:
    assert set(get_args(Suite.__value__)) == set(MODULES)


def test_the_default_suites_send_no_request() -> None:
    assert set(MODULES) - set(OFFLINE_SUITES) == {
        "descriptions",
        "advice",
        "conversation",
        "computed_facts_rehearsal",
    }


def test_a_suite_with_an_llm_does_not_start_with_a_stale_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(command, "installed_prompts", dict)
    with pytest.raises(StaleSDKError):
        command.run("advice")


def test_a_plan_chooses_its_suite() -> None:
    with pytest.raises(ValueError, match="give --plan with no suite"):
        command.run("advice", plan="computed-facts")


def test_each_suite_of_a_plan_names_the_prompts_that_it_measures() -> None:
    assert set(PLAN_SUITES) <= set(SOURCES)


def _collect(plan: Plan, seen: Collection[str], *, workers: int, progress: bool) -> list[Outcome]:
    assert (workers, progress) == (4, True)
    # a case of the run itself must not count as seen in a replay
    assert not seen
    return [
        Outcome(group, str(case), method, {"valid": float(method == "ours")})
        for group, count in plan.groups.items()
        for case in range(count)
        for method in plan.methods
    ]


def test_a_planned_run_writes_the_tests_of_the_plan_and_logs_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = attrs.evolve(PLAN, suite="advice")
    suite = types.ModuleType("planned_suite")
    monkeypatch.setattr(suite, "collect", _collect, raising=False)
    monkeypatch.setitem(sys.modules, "planned_suite", suite)
    monkeypatch.setattr(command, "PLAN_SUITES", {"advice": "planned_suite"})
    for module in (command, jobs):
        monkeypatch.setattr(module, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(command, "check_sdk", mock.create_autospec(command.check_sdk))
    monkeypatch.setattr(command, "read_plan", mock.create_autospec(command.read_plan, return_value=plan))
    monkeypatch.setattr(
        command,
        "permit",
        mock.create_autospec(command.permit, return_value=Permission("facts", "digest", plan)),
    )
    monkeypatch.setattr(command.Budget, "check", mock.create_autospec(command.Budget.check))
    monkeypatch.setattr(command, "merged_seen", mock.create_autospec(command.merged_seen, return_value=set()))
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused")
    monkeypatch.setattr("benchmark.comparison.runs.HEADLINES", {})
    assert command.run(plan="facts") == 0
    written = msgspec.json.decode((tmp_path / "advice.json").read_bytes())
    assert [verdict["shown"] for verdict in written["verdicts"]] == [True]
    assert [(event.event, event.plan) for event in read_log(tmp_path)] == [
        (Event.STARTED, "facts"),
        (Event.FINISHED, "facts"),
    ]
    add_seen(tmp_path, [outcome["case"] for outcome in written["outcomes"]])
    (tmp_path / "advice.json").rename(tmp_path / "first.json")
    (tmp_path / "advice.json").write_bytes((tmp_path / "first.json").read_bytes())
    assert command.run(plan="facts", replay=True) == 0
    assert (tmp_path / "advice.json").read_bytes() == (tmp_path / "first.json").read_bytes()
    assert len(read_log(tmp_path)) == 2
