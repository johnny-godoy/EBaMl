"""Tests of the lock on a run that costs money."""

from pathlib import Path

import attrs
import httpx2
import pytest
from benchmark.comparison import authorization
from benchmark.comparison.authorization import Budget, Permission, UnplannedCostError, merged_seen, permit
from benchmark.comparison.plans import PlanError, Status, plan_digest
from benchmark.comparison.runs import Event, RunEvent
from scripts.fixed_command import run_fixed

from tests.unit.benchmark.comparison.test_plans import PLAN

STARTED = RunEvent("run", Event.STARTED, "s", "commit", "2026-12-31", plan="plan")


def _git(root: Path, *words: str) -> None:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    run_fixed(["git", *identity, *words], cwd=root, check=True)


@pytest.fixture
def plan_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Build a repository whose plan is on ``origin/main``, outside of CI.

    Returns
    -------
    Path
        The file of the plan.

    """
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    path = tmp_path / "plan.yml"
    path.write_text("the plan", encoding="utf-8")
    results = tmp_path / authorization.RESULTS
    results.mkdir(parents=True)
    (results / "runs.jsonl").write_text("", encoding="utf-8")
    (results / "seen_cases.json").write_text('["old"]', encoding="utf-8")
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "plan")
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    return path


def test_a_merged_plan_may_run(plan_file: Path) -> None:
    permission = permit(plan_file, PLAN, ["s"], [], plan_file.parent)
    assert permission == Permission("plan", plan_digest(plan_file), PLAN)


def test_a_failed_run_may_start_again(plan_file: Path) -> None:
    log = [STARTED, attrs.evolve(STARTED, event=Event.FAILED)]
    assert permit(plan_file, PLAN, ["s"], log, plan_file.parent).name == "plan"


def test_a_finished_plan_gets_no_second_chance(plan_file: Path) -> None:
    with pytest.raises(PlanError, match="second chance"):
        permit(plan_file, PLAN, ["s"], [attrs.evolve(STARTED, event=Event.FINISHED)], plan_file.parent)


def test_a_draft_cannot_run(plan_file: Path) -> None:
    with pytest.raises(PlanError, match="is a draft"):
        permit(plan_file, attrs.evolve(PLAN, status=Status.DRAFT), ["s"], [], plan_file.parent)


def test_a_plan_with_an_open_choice_cannot_run(plan_file: Path) -> None:
    with pytest.raises(PlanError, match="the power is below"):
        permit(plan_file, attrs.evolve(PLAN, power=0.5), ["s"], [], plan_file.parent)


def test_an_attempt_that_failed_does_not_block_the_next_one_and_keeps_its_cases(plan_file: Path) -> None:
    results = plan_file.parent / authorization.RESULTS
    (results / "runs.jsonl").write_text("a failed attempt", encoding="utf-8")
    (results / "seen_cases.json").write_text('["old", "shown by the attempt"]', encoding="utf-8")
    assert permit(plan_file, PLAN, ["s"], [], plan_file.parent).name == "plan"
    assert merged_seen(plan_file.parent) == {"old"}


def test_ci_cannot_spend_money(plan_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {"ACTIONS": "true", "SERVER_URL": "s", "REPOSITORY": "a/b", "RUN_ID": "7"}.items():
        monkeypatch.setenv(f"GITHUB_{name}", value)
    with pytest.raises(PlanError, match="never in CI"):
        permit(plan_file, PLAN, ["s"], [], plan_file.parent)


def test_a_plan_that_changed_after_the_merge_cannot_run(plan_file: Path) -> None:
    plan_file.write_text("a nicer hypothesis", encoding="utf-8")
    with pytest.raises(PlanError, match=r"differs from the one of origin/main.*no commit holds"):
        permit(plan_file, PLAN, ["s"], [], plan_file.parent)


def test_code_that_nobody_merged_cannot_run(plan_file: Path) -> None:
    (plan_file.parent / "prompt.baml").write_text("a tuned prompt", encoding="utf-8")
    _git(plan_file.parent, "add", "-A")
    _git(plan_file.parent, "commit", "-q", "-m", "tune")
    with pytest.raises(PlanError, match="the commit is not on origin/main"):
        permit(plan_file, PLAN, ["s"], [], plan_file.parent)


def test_only_the_models_of_the_plan_may_cost_money() -> None:
    planned = Permission("plan", "", PLAN)
    planned.check("lab/writer")
    planned.check("lab/reader")
    Permission().check("lab/another:free")
    for permission in (planned, Permission()):
        with pytest.raises(UnplannedCostError, match="lab/another costs money"):
            permission.check("lab/another")


@pytest.fixture(name="bills")
def _bills(monkeypatch: pytest.MonkeyPatch) -> list[float | None]:
    """Script what the key has spent at each look. ``None`` is an outage of OpenRouter.

    Returns
    -------
    list[float | None]
        The bills, which the test fills.

    """
    bills: list[float | None] = []

    def get(address: str, **_options: dict[str, str] | int) -> httpx2.Response:
        bill = bills.pop(0)
        request = httpx2.Request("GET", address)
        if bill is None:
            return httpx2.Response(503, request=request)
        return httpx2.Response(200, content=f'{{"data": {{"usage": {bill}}}}}'.encode(), request=request)

    monkeypatch.setattr(authorization.httpx2, "get", get)
    monkeypatch.setattr(authorization, "LOOK_SECONDS", 0)
    return bills


def test_a_run_stops_when_the_budget_is_spent(bills: list[float | None], tmp_path: Path) -> None:
    bills.extend([30, 34.9, 35])
    permission = Permission("plan", "", PLAN, Budget("key", 5, tmp_path / "raw/plan.json"))
    permission.check("lab/writer")
    permission.check("lab/reader")
    permission.check("lab/another:free")
    with pytest.raises(UnplannedCostError, match=r"allows \$5, and its attempts spent \$5.00"):
        permission.check("lab/writer")


def test_a_second_attempt_shares_the_budget_of_the_first(bills: list[float | None], tmp_path: Path) -> None:
    bills.extend([30, 36])
    Budget("key", 5, tmp_path / "plan.json").check()
    with pytest.raises(UnplannedCostError, match="spent"):
        Budget("key", 5, tmp_path / "plan.json").check()


def test_a_budget_needs_the_key_of_the_first_attempt(bills: list[float | None], tmp_path: Path) -> None:
    bills.extend([30, 1])
    budget = Budget("key", 5, tmp_path / "plan.json")
    budget.check()
    with pytest.raises(UnplannedCostError, match="another key"):
        budget.check()


def test_the_bill_is_not_read_for_each_request(
    bills: list[float | None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(authorization, "LOOK_SECONDS", 60)
    bills.extend([30, 36])
    budget = Budget("key", 5, tmp_path / "plan.json")
    budget.check()
    budget.check()
    assert bills == [36]


def test_only_a_long_outage_of_the_bill_stops_the_run(
    bills: list[float | None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bills.extend([30, None, None])
    budget = Budget("key", 5, tmp_path / "plan.json")
    budget.check()
    budget.check()
    monkeypatch.setattr(authorization, "BLIND_SECONDS", -1)
    with pytest.raises(httpx2.HTTPError):
        budget.check()


def test_a_run_does_not_start_without_the_bill(bills: list[float | None], tmp_path: Path) -> None:
    bills.append(None)
    with pytest.raises(httpx2.HTTPError):
        Budget("key", 5, tmp_path / "plan.json").check()
