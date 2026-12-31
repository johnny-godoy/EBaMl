"""The scores of a recourse plan, computed from the model and never from what a method says about its own plan.

The module imports no compared method, so the unit tests run without the group ``comparison``.
"""

import itertools
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

import attrs
import numpy as np
import numpy.typing as npt

from benchmark.comparison.estimates import Estimate, estimate
from benchmark.comparison.jobs import attempt

# Two plans tie if their distances differ by less than this share. The packages take slightly different values inside
# the same bin, such as its edge or its edge plus a small step, and that choice is not a better plan.
TIE_SHARE = 0.01

type Row = npt.NDArray[np.object_]
# a fitted method gives the plans of one person, each one as a whole row
type Method = Callable[[Row], list[Row]]


class Predictor(Protocol):
    """A model whose class 1 is the good outcome."""

    def predict(self, rows: Row, /) -> npt.NDArray[np.int_]:
        """Predict the class of each row."""
        ...


@attrs.frozen
class Plan:
    """One plan of a method for one person, scored against the model.

    ``refit_share`` is ``None`` if no refitted model checks the plan. ``to_missing`` tells whether the plan moves a
    feature to a code of a missing record.
    """

    valid: bool
    distance: float
    changed: int
    refit_share: float | None
    breaks_limits: bool
    to_missing: bool = False


@attrs.frozen
class Answer:
    """What a method gave for one person.

    Attributes
    ----------
    person: int
        The position of the person in the rejected test rows.
    plans: list[Plan]
        The plans. An empty list is a failure.
    diversity: float | None
        The mean distance between two plans, or ``None`` with fewer than two plans.
    seconds: float
        The time of the call.
    error: str
        The name of the exception, or an empty text.

    """

    person: int
    plans: list[Plan]
    diversity: float | None
    seconds: float
    error: str


@attrs.frozen
class MethodRun:
    """The answers of one method on one dataset in one scenario."""

    dataset: str
    scenario: str
    method: str
    answers: list[Answer]


@attrs.frozen
class Ruler:
    """The one distance that scores every method: the deviation-scaled l1 distance, and 1 for each changed category."""

    names: Sequence[str]
    deviations: Mapping[str, float]

    def parts(self, first: Row, second: Row) -> list[float]:
        """Measure the distance of each feature between two rows.

        Parameters
        ----------
        first: Row
            One row.
        second: Row
            The other row.

        Returns
        -------
        list[float]
            The distance of each feature.

        """
        return [
            abs(float(left) - float(right)) / self.deviations[name]
            if name in self.deviations
            else float(str(left) != str(right))
            for name, left, right in zip(self.names, first, second, strict=True)
        ]

    def distance(self, first: Row, second: Row) -> float:
        """Sum the distances of the features between two rows.

        Parameters
        ----------
        first: Row
            One row.
        second: Row
            The other row.

        Returns
        -------
        float
            The distance.

        """
        return float(sum(self.parts(first, second)))


@attrs.frozen
class Judge:
    """Everything that scores a plan, and that no method sees.

    ``missing_below`` is the least real value of the data, if the values below it are codes of missing records.
    """

    model: Predictor
    refits: Sequence[Predictor]
    ruler: Ruler
    immutable: Sequence[str]
    limit_seconds: float | None = None
    missing_below: float | None = None

    def score(self, person: Row, plan: Row) -> Plan:
        """Score one plan of a person.

        Parameters
        ----------
        person: Row
            The person.
        plan: Row
            The row that the method returned.

        Returns
        -------
        Plan
            The scores.

        """
        parts = self.ruler.parts(person, plan)
        row = plan.reshape(1, -1)
        moved = [name for name, part in zip(self.ruler.names, parts, strict=True) if part > 0]
        return Plan(
            valid=bool(self.model.predict(row)[0] == 1),
            distance=float(sum(parts)),
            changed=len(moved),
            refit_share=float(np.mean([refit.predict(row)[0] == 1 for refit in self.refits])) if self.refits else None,
            breaks_limits=any(name in self.immutable for name in moved),
            to_missing=self.missing_below is not None
            and any(
                name in self.ruler.deviations and float(value) < self.missing_below
                for name, value in zip(self.ruler.names, plan, strict=True)
                if name in moved
            ),
        )

    def judge(self, position: int, person: Row, method: Method) -> Answer:
        """Ask a method for the plans of a person, and score them.

        Parameters
        ----------
        position: int
            The position of the person.
        person: Row
            The person.
        method: Method
            The method.

        Returns
        -------
        Answer
            The scored answer. An exception of the method is a failure with its name.

        """
        found = attempt(lambda: method(person.copy()), limit_seconds=self.limit_seconds)
        plans = found.result or []
        distances = list(itertools.starmap(self.ruler.distance, itertools.combinations(plans, 2)))
        return Answer(
            person=position,
            plans=[self.score(person, plan) for plan in plans],
            diversity=float(np.mean(distances)) if distances else None,
            seconds=found.seconds,
            error=found.error,
        )


@attrs.frozen
class Summary:
    """The scores of one method on one dataset in one scenario.

    Attributes
    ----------
    dataset: str
        The dataset.
    scenario: str
        The scenario.
    method: str
        The method.
    people: int
        The people that the method was asked about.
    solved: int
        The people who got at least one plan that the model accepts and that breaks no limit.
    distance: Estimate | None
        The distance of the shortest good plan of each solved person.
    changed: Estimate | None
        The number of changed features of that plan.
    refit_share: Estimate | None
        The share of the refitted models that accept that plan.
    excess: Estimate | None
        The distance of that plan divided by the shortest distance that any method found for the person, minus 1.
    shortest: int
        The people for whom no method found a good plan that is shorter by more than ``TIE_SHARE``.
    plans: float
        The mean number of good plans.
    invalid: int
        The plans that the model rejects or that break a limit.
    to_missing: int
        The number of people who get a plan that moves a feature to a code of a missing record.
    diversity: Estimate | None
        The mean distance between the plans of a person.
    median_seconds: float
        The median time of a call.
    errors: dict[str, int]
        The number of people for each exception.

    """

    dataset: str
    scenario: str
    method: str
    people: int
    solved: int
    distance: Estimate | None
    changed: Estimate | None
    refit_share: Estimate | None
    excess: Estimate | None
    shortest: int
    plans: float
    invalid: int
    to_missing: int
    diversity: Estimate | None
    median_seconds: float
    errors: dict[str, int]


def _good_plans(answer: Answer) -> list[Plan]:
    return [plan for plan in answer.plans if plan.valid and not plan.breaks_limits]


def summarize(run: MethodRun, rivals: Sequence[MethodRun]) -> Summary:
    """Summarize the answers of a method.

    Parameters
    ----------
    run: MethodRun
        The answers of the method.
    rivals: Sequence[MethodRun]
        The answers of every method on the same dataset and scenario, with this method.

    Returns
    -------
    Summary
        The scores.

    """
    shortest: dict[int, float] = {}
    for answer in itertools.chain.from_iterable(rival.answers for rival in rivals):
        for plan in _good_plans(answer):
            shortest[answer.person] = min(plan.distance, shortest.get(answer.person, np.inf))
    best = {
        answer.person: min(plans, key=lambda plan: plan.distance)
        for answer in run.answers
        if (plans := _good_plans(answer))
    }
    return Summary(
        dataset=run.dataset,
        scenario=run.scenario,
        method=run.method,
        people=len(run.answers),
        solved=len(best),
        distance=estimate([plan.distance for plan in best.values()]),
        changed=estimate([plan.changed for plan in best.values()]),
        refit_share=estimate([plan.refit_share for plan in best.values() if plan.refit_share is not None]),
        excess=estimate([plan.distance / shortest[person] - 1 for person, plan in best.items()]),
        shortest=sum(plan.distance <= shortest[person] * (1 + TIE_SHARE) for person, plan in best.items()),
        plans=float(np.mean([len(_good_plans(answer)) for answer in run.answers])),
        to_missing=sum(any(plan.to_missing for plan in answer.plans) for answer in run.answers),
        invalid=sum(len(answer.plans) - len(_good_plans(answer)) for answer in run.answers),
        diversity=estimate([answer.diversity for answer in run.answers if answer.diversity is not None]),
        median_seconds=float(np.median([answer.seconds for answer in run.answers])),
        errors=dict(Counter(answer.error for answer in run.answers if answer.error)),
    )
