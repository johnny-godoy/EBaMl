"""Tests of the lock on a run that costs money."""

from pathlib import Path

import attrs
import httpx2
import pytest
from benchmark.comparison import authorization
from benchmark.comparison.authorization import Permission, UnplannedCostError, check_credit, permit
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
    """Build a repository whose plan is on ``origin/main``, inside a run of GitHub Actions.

    Returns
    -------
    Path
        The file of the plan.

    """
    for name, value in {"ACTIONS": "true", "SERVER_URL": "s", "REPOSITORY": "a/b", "RUN_ID": "7"}.items():
        monkeypatch.setenv(f"GITHUB_{name}", value)
    path = tmp_path / "plan.yml"
    path.write_text("the plan", encoding="utf-8")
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


def test_a_run_on_another_machine_cannot_cost_money(plan_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS")
    with pytest.raises(PlanError, match="workflow"):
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


def _serve_limit(monkeypatch: pytest.MonkeyPatch, limit: str) -> None:
    def get(address: str, **_options: dict[str, str] | int) -> httpx2.Response:
        body = f'{{"data": {{"limit_remaining": {limit}}}}}'
        return httpx2.Response(200, content=body.encode(), request=httpx2.Request("GET", address))

    monkeypatch.setattr(authorization.httpx2, "get", get)


def test_a_key_within_the_budget_may_run(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve_limit(monkeypatch, "5")
    check_credit("key", 5)


@pytest.mark.parametrize(("limit", "amount"), [("null", "any amount"), ("5.5", r"\$5.5")])
def test_a_key_that_can_pass_the_budget_cannot_run(monkeypatch: pytest.MonkeyPatch, limit: str, amount: str) -> None:
    _serve_limit(monkeypatch, limit)
    with pytest.raises(UnplannedCostError, match=f"may spend {amount}, and the plan allows"):
        check_credit("key", 5)
