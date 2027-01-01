"""Decide whether a run may spend money.

A run that costs money follows a plan of ``main``, and a person starts it. It never runs in CI, where a push or a
schedule could start it. It stops at the budget of the plan, and a second attempt after a failure shares the budget of
the first one. A free model needs no plan, and its results are exploratory.
"""

import threading
import time
from collections.abc import Sequence
from pathlib import Path

import attrs
import httpx2
import msgspec
from scripts.fixed_command import run_fixed

from benchmark.comparison.cases import SEEN_FILE, parse_seen
from benchmark.comparison.plans import FREE, Plan, PlanError, Status, plan_digest, plan_problems
from benchmark.comparison.provenance import ROOT
from benchmark.comparison.runs import LOG_FILE, Event, RunEvent, workflow_address

MAIN = "origin/main"
KEY_ADDRESS = "https://openrouter.ai/api/v1/key"
TIMEOUT_SECONDS = 60
RESULTS = "benchmark/comparison/results"
# The time between two looks at the bill. The requests of this time can pass the budget, by cents for a cheap model.
LOOK_SECONDS = 15
# how long a run may go on while OpenRouter does not tell the bill
BLIND_SECONDS = 300


class UnplannedCostError(RuntimeError):
    """A request would cost money, and no plan allows it."""


@attrs.frozen
class _Key:
    usage: float


@attrs.frozen
class _KeyReply:
    data: _Key


@attrs.define
class Budget:
    """Stops a run when its plan has spent its budget.

    The key may have credit for other work, so its own limit does not stop the run. OpenRouter counts what the key
    spends, with the requests of EBaMl itself. Other work with the same key counts too, so it can stop a run early.

    Attributes
    ----------
    key: str
        The key of OpenRouter.
    most_dollars: float
        What all attempts of the plan may spend together.
    start: Path
        The file with the bill of the key before the first attempt.

    """

    key: str = attrs.field(repr=False)
    most_dollars: float
    start: Path
    _looked: float | None = attrs.field(default=None, init=False)
    _lock: threading.Lock = attrs.field(factory=threading.Lock, init=False, repr=False)

    def check(self) -> None:
        """Compare the bill with the budget, if the last look is some time ago.

        Raises
        ------
        UnplannedCostError
            If the budget is spent, or if the key is not the one of the first attempt.
        httpx2.HTTPError
            If OpenRouter does not tell the bill for a long time.

        """
        with self._lock:
            now = time.monotonic()
            if self._looked is not None and now - self._looked < LOOK_SECONDS:
                return
            try:
                bill = self._bill()
            except httpx2.HTTPError:
                if self._looked is None or now - self._looked > BLIND_SECONDS:
                    raise
                return
            self._looked = now
            if not self.start.exists():
                self.start.parent.mkdir(parents=True, exist_ok=True)
                self.start.write_bytes(msgspec.json.encode(bill))
            spent = bill - msgspec.json.decode(self.start.read_bytes(), type=float)
        if spent < 0:
            msg = "the first attempt of the plan used another key, so the budget cannot be checked"
            raise UnplannedCostError(msg)
        if spent >= self.most_dollars:
            msg = f"the plan allows ${self.most_dollars:g}, and its attempts spent ${spent:.2f}"
            raise UnplannedCostError(msg)

    def _bill(self) -> float:
        response = httpx2.get(KEY_ADDRESS, headers={"Authorization": f"Bearer {self.key}"}, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        return msgspec.json.decode(response.content, type=_KeyReply).data.usage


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
    budget: Budget | None
        What stops the run when the plan has spent its budget.

    """

    name: str = ""
    digest: str = ""
    plan: Plan | None = None
    budget: Budget | None = None

    def check(self, model: str) -> None:
        """Refuse a model that costs money if the plan does not name it, or if the budget is spent.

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
        if self.budget is not None:
            self.budget.check()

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
    # an attempt that failed wrote to these two files, and the next attempt must still be able to start
    written = [f":!{RESULTS}/{name}" for name in (LOG_FILE, SEEN_FILE)]
    if _git(root, "status", "--porcelain", "--untracked-files=no", "--", ".", *written):
        problems.append("the working tree has changes that no commit holds")
    commit = _git(root, "rev-parse", "HEAD").strip()
    if not commit or _git(root, "merge-base", "HEAD", MAIN).strip() != commit:
        problems.append(f"the commit is not on {MAIN}")
    return problems


def merged_seen(root: Path = ROOT) -> set[str]:
    """Read the seen cases of ``main``.

    An attempt that failed put its own cases on the list of the working tree. The next attempt must take the same cases,
    or it pays again and leaves cases out that somebody saw.

    Parameters
    ----------
    root: Path
        The root of the repository.

    Returns
    -------
    set[str]
        The names of the cases.

    """
    return parse_seen(_git(root, "show", f"{MAIN}:{RESULTS}/{SEEN_FILE}"))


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
    if workflow_address():
        problems.append("a run that costs money starts on demand, and never in CI")
    return problems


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
