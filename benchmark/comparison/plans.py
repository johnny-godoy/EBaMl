"""The plan of a confirmatory experiment: what it tests, on how many cases, and when a claim counts as shown.

A plan is a file of ``benchmark/comparison/plans/``. It is merged to ``main`` before the first paid request, so nobody
can choose the hypothesis, the score or the sample size after a look at the results. ``confirmation.py`` runs the tests
that the plan names, and no others. ``authorization.py`` refuses a paid run with no such plan.
"""

import hashlib
import math
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

import attrs
import msgspec
import yaml
from scipy import stats

from benchmark.comparison.estimates import CONFIDENCE

PLANS_DIR = Path(__file__).resolve().parent / "plans"
# a study with less power than this often misses the effect that it looks for
LOWEST_POWER = 0.8
FREE = ":free"


class PlanError(ValueError):
    """A plan leaves a choice open that must be fixed before the run."""


class Status(StrEnum):
    """Whether a plan can start a run."""

    DRAFT = "draft"
    READY = "ready"


class Role(StrEnum):
    """What a hypothesis is for. Only the primary one decides the question of the plan."""

    PRIMARY = "primary"
    SECONDARY = "secondary"


class Claim(StrEnum):
    """What a hypothesis says about two methods.

    ``BETTER`` says that the first method has the higher score. ``EQUIVALENT`` says that the two scores differ by less
    than the smallest effect. A test that finds no difference shows neither of them.
    """

    BETTER = "better"
    EQUIVALENT = "equivalent"


@attrs.frozen
class Hypothesis:
    """One claim about two methods.

    Attributes
    ----------
    name: str
        A short name.
    role: Role
        Whether the hypothesis decides the question.
    claim: Claim
        What it says.
    first: str
        The method that the claim is about.
    second: str
        The method that it is compared with.
    score: str
        The score, from 0 to 1, where 1 is best.
    smallest_effect: float
        The smallest difference of the scores that matters to a user. It is also the margin of an equivalence.
    groups: list[str]
        The groups of cases that count. An empty list means every group.

    """

    name: str
    role: Role
    claim: Claim
    first: str
    second: str
    score: str
    smallest_effect: float
    groups: list[str] = attrs.field(factory=list)


@attrs.frozen
class Models:
    """The LLMs of a run, each with its full name, and the one provider that serves each of them."""

    writers: list[str]
    reader: str
    providers: dict[str, str]


@attrs.frozen
class Plan:
    """A confirmatory experiment.

    Attributes
    ----------
    status: Status
        Whether the plan can start a run.
    question: str
        The question that the primary hypothesis answers.
    suite: str
        The suite that collects the scores.
    methods: list[str]
        Every method that runs, also those that no hypothesis names.
    groups: dict[str, int]
        The number of held-out cases of each group.
    hypotheses: list[Hypothesis]
        The claims. Exactly one is primary.
    models: Models
        The LLMs.
    power: float
        The wanted probability of finding the smallest effect if it is real.
    spread: float
        The expected standard deviation of the paired differences.
    spread_source: str
        Where the spread comes from, such as a pilot on development cases.
    exclusions: list[str]
        The rules that keep a case out. Each one reads the case only, never an answer.
    most_dollars: float
        What all attempts of the run may spend together.

    """

    status: Status
    question: str
    suite: str
    methods: list[str]
    groups: dict[str, int]
    hypotheses: list[Hypothesis]
    models: Models
    power: float
    spread: float
    spread_source: str
    exclusions: list[str]
    most_dollars: float

    def cases_of(self, hypothesis: Hypothesis) -> int:
        """Count the cases that a hypothesis tests.

        Parameters
        ----------
        hypothesis: Hypothesis
            A hypothesis of the plan.

        Returns
        -------
        int
            The number of cases of its groups.

        """
        return sum(count for group, count in self.groups.items() if group in (hypothesis.groups or self.groups))


def needed_cases(claim: Claim, smallest_effect: float, spread: float, power: float) -> int:
    """Compute the number of cases that a paired comparison needs, with the normal approximation.

    Parameters
    ----------
    claim: Claim
        The claim.
    smallest_effect: float
        The smallest difference that matters.
    spread: float
        The standard deviation of the paired differences.
    power: float
        The wanted probability of showing the claim if it is true. For an equivalence, true means no difference.

    Returns
    -------
    int
        The number of cases.

    """
    tail = (1 - CONFIDENCE) / 2
    # an equivalence must pass two tests, one for each side, so each side may miss only half as often
    miss = (1 - power) / 2 if claim is Claim.EQUIVALENT else 1 - power
    distance = float(stats.norm.isf(tail)) + float(stats.norm.isf(miss))
    cases = math.ceil((distance * spread / smallest_effect) ** 2)
    if claim is Claim.EQUIVALENT:
        # with fewer cases, not even equal scores for each case rule out a difference of this size (confirmation.py)
        cases = max(cases, math.ceil(math.log(tail) / math.log1p(-smallest_effect)))
    return cases


def _hypothesis_problems(plan: Plan, hypothesis: Hypothesis) -> list[str]:
    label = f"hypothesis {hypothesis.name!r}"
    if not 0 < hypothesis.smallest_effect < 1:
        return [f"{label}: the smallest effect must lie between 0 and 1"]
    problems = [
        f"{label}: {method!r} is no method of the plan"
        for method in (hypothesis.first, hypothesis.second)
        if method not in plan.methods
    ]
    problems += [
        f"{label}: {group!r} is no group of the plan" for group in hypothesis.groups if group not in plan.groups
    ]
    needed = needed_cases(hypothesis.claim, hypothesis.smallest_effect, plan.spread, plan.power)
    if plan.cases_of(hypothesis) < needed:
        problems.append(f"{label}: it has {plan.cases_of(hypothesis)} cases and needs {needed}")
    return problems


def plan_problems(plan: Plan, suites: Sequence[str]) -> list[str]:
    """List what a plan leaves open.

    Parameters
    ----------
    plan: Plan
        The plan.
    suites: Sequence[str]
        The suites that can run a plan.

    Returns
    -------
    list[str]
        The problems. It is empty for a plan that can run.

    """
    if not 0 < plan.power < 1 or plan.spread <= 0:
        return ["the power must lie between 0 and 1, and the spread above 0"]
    primary = sum(hypothesis.role is Role.PRIMARY for hypothesis in plan.hypotheses)
    names = [hypothesis.name for hypothesis in plan.hypotheses]
    llms = [*plan.models.writers, plan.models.reader]
    checks = {
        f"exactly one hypothesis must be primary, not {primary}": primary == 1,
        "two hypotheses have the same name": len(set(names)) == len(names),
        f"the power is below {LOWEST_POWER}": plan.power >= LOWEST_POWER,
        "the spread needs its source": bool(plan.spread_source.strip()),
        "the reader must differ from each writer": plan.models.reader not in plan.models.writers,
        "name at least one writer": bool(plan.models.writers),
        "name one provider for each model": all(plan.models.providers.get(name) for name in llms),
        "name each model with its full name, not a router": all(
            "/" in name and not name.startswith("openrouter/") for name in llms
        ),
        "give a budget above 0": plan.most_dollars > 0,
        f"no suite {plan.suite!r} can run a plan": plan.suite in suites,
    }
    problems = [problem for problem, holds in checks.items() if not holds]
    for hypothesis in plan.hypotheses:
        problems += _hypothesis_problems(plan, hypothesis)
    return problems


def read_plan(path: Path) -> Plan:
    """Read a plan.

    Parameters
    ----------
    path: Path
        The YAML file.

    Returns
    -------
    Plan
        The plan.

    Raises
    ------
    PlanError
        If a field is missing, unknown or of the wrong type.

    """
    fields = yaml.safe_load(path.read_text(encoding="utf-8"))
    unknown = set(fields) - {field.name for field in attrs.fields(Plan)}
    if unknown:
        msg = f"{path.name}: unknown fields {sorted(unknown)}"
        raise PlanError(msg)
    try:
        return msgspec.convert(fields, Plan)
    except msgspec.ValidationError as error:
        msg = f"{path.name}: {error}"
        raise PlanError(msg) from error


def plan_digest(path: Path) -> str:
    """Hash a plan, so that the log of the runs names the version that a run followed.

    Parameters
    ----------
    path: Path
        The YAML file.

    Returns
    -------
    str
        The SHA-256 of its bytes.

    """
    return hashlib.sha256(path.read_bytes()).hexdigest()
