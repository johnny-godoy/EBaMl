"""Decide whether a run may spend money.

A run that costs money follows a plan of ``main``, runs once, and runs in GitHub Actions. GitHub keeps its own list of
the runs of a workflow, and no commit can change that list. A free model needs no plan, and its results are exploratory.
"""

from collections.abc import Sequence
from pathlib import Path

import attrs
import httpx2
import msgspec
from scripts.fixed_command import run_fixed

from benchmark.comparison.plans import FREE, Plan, PlanError, Status, plan_digest, plan_problems
from benchmark.comparison.provenance import ROOT
from benchmark.comparison.runs import Event, RunEvent, workflow_address

MAIN = "origin/main"
KEY_ADDRESS = "https://openrouter.ai/api/v1/key"
TIMEOUT_SECONDS = 60


class UnplannedCostError(RuntimeError):
    """A request would cost money, and no plan allows it."""


@attrs.frozen
class Permission:
    """What the current run may do.

    Attributes
    ----------
    name: str
        The name of the plan, or an empty text for an exploratory run.
    digest: str
        The SHA-256 of the plan.
    plan: Plan | None
        The plan.

    """

    name: str = ""
    digest: str = ""
    plan: Plan | None = None

    def check(self, model: str) -> None:
        """Refuse a model that costs money and that the plan does not name.

        Parameters
        ----------
        model: str
            The model at OpenRouter.

        Raises
        ------
        UnplannedCostError
            If the run may not use the model.

        """
        if model.endswith(FREE):
            return
        if self.plan is None or model not in {*self.plan.models.writers, self.plan.models.reader}:
            msg = (
                f"{model} costs money, and no plan of this run names it. Use a free model for an exploratory run, or"
                " write a plan (benchmark/comparison/README.md, 'A run that costs money')."
            )
            raise UnplannedCostError(msg)

    def provider(self, model: str) -> str:
        """Name the one provider that may serve a model.

        Parameters
        ----------
        model: str
            The model.

        Returns
        -------
        str
            The provider, or an empty text for any provider.

        """
        return "" if self.plan is None else self.plan.models.providers.get(model, "")


def _git(root: Path, *words: str) -> str:
    return run_fixed(["git", *words], cwd=root).stdout


def state_problems(path: Path, root: Path = ROOT) -> list[str]:
    """Say why the working tree is not the one that a reviewer merged.

    Parameters
    ----------
    path: Path
        The file of the plan.
    root: Path
        The root of the repository.

    Returns
    -------
    list[str]
        The problems.

    """
    merged = _git(root, "show", f"{MAIN}:{path.relative_to(root).as_posix()}")
    problems = [] if merged == path.read_text(encoding="utf-8") else [f"the plan differs from the one of {MAIN}"]
    if _git(root, "status", "--porcelain", "--untracked-files=no"):
        problems.append("the working tree has changes that no commit holds")
    commit = _git(root, "rev-parse", "HEAD").strip()
    if not commit or _git(root, "merge-base", "HEAD", MAIN).strip() != commit:
        problems.append(f"the commit is not on {MAIN}")
    return problems


def run_problems(name: str, plan: Plan, suites: Sequence[str], log: Sequence[RunEvent]) -> list[str]:
    """Say why a plan cannot start a run.

    Parameters
    ----------
    name: str
        The name of the plan.
    plan: Plan
        The plan.
    suites: Sequence[str]
        The suites that can run a plan.
    log: Sequence[RunEvent]
        The log of the runs.

    Returns
    -------
    list[str]
        The problems.

    """
    problems = plan_problems(plan, suites)
    if plan.status is not Status.READY:
        problems.append("the plan is a draft")
    if any(event.plan == name and event.event is Event.FINISHED for event in log):
        problems.append("the plan has a finished run, and a second one would be a second chance")
    if not workflow_address():
        problems.append("a run that costs money starts from the workflow 'Comparison confirm' on GitHub")
    return problems


@attrs.frozen
class _Key:
    # OpenRouter gives null for a key with no limit
    limit_remaining: float | None = None


@attrs.frozen
class _KeyReply:
    data: _Key


def check_credit(key: str, most_dollars: float) -> None:
    """Check that OpenRouter itself stops the run at the budget of the plan.

    Parameters
    ----------
    key: str
        The key of OpenRouter.
    most_dollars: float
        The budget.

    Raises
    ------
    UnplannedCostError
        If the key has no credit limit, or more credit than the budget.

    """
    response = httpx2.get(KEY_ADDRESS, headers={"Authorization": f"Bearer {key}"}, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    left = msgspec.json.decode(response.content, type=_KeyReply).data.limit_remaining
    if left is None or left > most_dollars:
        msg = (
            f"the key may spend {'any amount' if left is None else f'${left:g}'}, and the plan allows ${most_dollars:g}"
        )
        raise UnplannedCostError(msg)


def permit(path: Path, plan: Plan, suites: Sequence[str], log: Sequence[RunEvent], root: Path = ROOT) -> Permission:
    """Allow the run of a plan.

    Parameters
    ----------
    path: Path
        The file of the plan.
    plan: Plan
        Its content.
    suites: Sequence[str]
        The suites that can run a plan.
    log: Sequence[RunEvent]
        The log of the runs.
    root: Path
        The root of the repository.

    Returns
    -------
    Permission
        The permission of the run.

    Raises
    ------
    PlanError
        If the plan cannot start a run. The message lists each reason.

    """
    problems = run_problems(path.stem, plan, suites, log) + state_problems(path, root)
    if problems:
        msg = f"The plan {path.stem} cannot run: {'; '.join(problems)}."
        raise PlanError(msg)
    return Permission(path.stem, plan_digest(path), plan)
