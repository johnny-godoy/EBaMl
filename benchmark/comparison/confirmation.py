"""Test the hypotheses of a plan, and nothing else.

A suite of a plan returns one ``Outcome`` for each case and method. This module chooses the test, so the author of a
suite has no choice left after the run:

- A run with a missing, a double or an unplanned outcome gives no result, and the error names no score.
- A failed reply keeps its place, and it has the score 0. Nobody can drop it.
- The primary hypothesis has the full error rate. Holm corrects the secondary ones, so that many tests do not find an
  effect by chance.
- "Better" needs a permutation test of the paired differences. "Equivalent" needs a test of its own: a missing
  difference is no proof of equality.

The outcomes of the cases must be independent. If a case has several repeats, average them first.
"""

import itertools
from collections import Counter
from collections.abc import Mapping, Sequence

import attrs
import numpy as np
import numpy.typing as npt
from scipy import stats

from benchmark.comparison.estimates import CONFIDENCE, Estimate, paired_difference
from benchmark.comparison.plans import Claim, Hypothesis, Plan, Role
from benchmark.comparison.tables import SEED

PERMUTATIONS = 9999


class IncompleteRunError(RuntimeError):
    """The outcomes are not the ones that the plan asks for, so they give no result."""


@attrs.frozen
class Outcome:
    """What one method gave for one case.

    Attributes
    ----------
    group: str
        The group of the case.
    case: str
        The key of the case. The methods of one case are compared with each other.
    method: str
        The method.
    scores: Mapping[str, float]
        Each score of the plan, from 0 to 1. A failure needs none.
    failure: str
        Why the method gave no answer, or an empty text.

    """

    group: str
    case: str
    method: str
    scores: Mapping[str, float]
    failure: str = ""


@attrs.frozen
class Verdict:
    """The result of one hypothesis.

    Attributes
    ----------
    hypothesis: Hypothesis
        The hypothesis.
    difference: Estimate
        The mean score of the first method minus that of the second, with the interval of a paired t-test.
    p_value: float
        The p-value of the test of the claim.
    adjusted_p_value: float
        The p-value after the correction of Holm. For the primary hypothesis, it equals ``p_value``.
    shown: bool
        Whether the run shows the claim. ``False`` does not mean that the claim is false.

    """

    hypothesis: Hypothesis
    difference: Estimate
    p_value: float
    adjusted_p_value: float
    shown: bool


@attrs.frozen
class MethodCount:
    """How many planned cases of a method ended with an answer, and how many failed."""

    method: str
    planned: int
    answered: int
    failures: dict[str, int]


@attrs.frozen
class Confirmation:
    """The result of a plan: the verdicts, the counts, and each outcome behind them."""

    question: str
    verdicts: list[Verdict]
    counts: list[MethodCount]
    outcomes: list[Outcome]


def check_complete(plan: Plan, outcomes: Sequence[Outcome]) -> None:
    """Check that a run has each planned outcome once.

    Parameters
    ----------
    plan: Plan
        The plan.
    outcomes: Sequence[Outcome]
        The outcomes.

    Raises
    ------
    IncompleteRunError
        If an outcome is missing, double or unplanned, or if a score is missing or outside 0 to 1.

    """
    cases = {(outcome.group, outcome.case) for outcome in outcomes}
    found = Counter(group for group, _ in cases)
    if found != Counter(plan.groups):
        msg = f"the plan asks for the cases {plan.groups}, and the run has {dict(found)}"
        raise IncompleteRunError(msg)
    pairs = Counter((outcome.group, outcome.case, outcome.method) for outcome in outcomes)
    wanted = {(*case, method) for case, method in itertools.product(cases, plan.methods)}
    if pairs.keys() != wanted or set(pairs.values()) != {1}:
        msg = f"each case needs one outcome of each method: {len(wanted)} are planned, and the run has {len(outcomes)}"
        raise IncompleteRunError(msg)
    needed = {hypothesis.score for hypothesis in plan.hypotheses}
    for outcome in outcomes:
        if not outcome.failure and not all(0 <= outcome.scores.get(score, -1) <= 1 for score in needed):
            msg = f"{outcome.method} on {outcome.case} lacks a score of the plan, or has one outside 0 to 1"
            raise IncompleteRunError(msg)


def _scores(outcomes: Sequence[Outcome], hypothesis: Hypothesis, method: str) -> list[float]:
    own = [
        outcome
        for outcome in outcomes
        if outcome.method == method and (not hypothesis.groups or outcome.group in hypothesis.groups)
    ]
    own.sort(key=lambda outcome: (outcome.group, outcome.case))
    return [0.0 if outcome.failure else float(outcome.scores[hypothesis.score]) for outcome in own]


def _better(differences: npt.NDArray[np.float64]) -> float:
    """Test whether the mean of the differences is 0, with random signs.

    Returns
    -------
    float
        The two-sided p-value. It is 1 if the first method is not ahead.

    """
    if differences.mean() <= 0:
        return 1.0
    test = stats.permutation_test(
        (differences,),
        np.mean,
        permutation_type="samples",
        n_resamples=PERMUTATIONS,
        rng=np.random.default_rng(SEED),
    )
    return float(test.pvalue)


def _equivalent(differences: npt.NDArray[np.float64], margin: float) -> float:
    """Test whether the mean of the differences lies inside the margin, with two one-sided t-tests.

    The t-test takes equal scores for each case as certainty. But if the true difference is the margin, two scores
    differ for a share of at least the margin of the cases, so ``count`` equal pairs have a probability of up to
    ``(1 - margin) ** count``. The p-value never falls below that.

    Returns
    -------
    float
        The p-value, doubled so that it agrees with the two-sided interval of ``CONFIDENCE``.

    """
    count = len(differences)
    floor = (1 - margin) ** count
    error = float(differences.std(ddof=1)) / np.sqrt(count)
    room = margin - abs(float(differences.mean()))
    if room <= 0:
        return 1.0
    one_sided = float(stats.t.sf(room / error, count - 1)) if error > 0 else 0.0
    return min(1.0, 2 * max(one_sided, floor))


def holm(p_values: Sequence[float]) -> list[float]:
    """Correct the p-values of several tests (Holm, 1979).

    Parameters
    ----------
    p_values: Sequence[float]
        The p-values.

    Returns
    -------
    list[float]
        The corrected p-values in the same order. The chance that any true null hypothesis falls below a limit is at
        most that limit.

    """
    order = sorted(range(count := len(p_values)), key=lambda position: p_values[position])
    corrected = [0.0] * count
    largest = 0.0
    for rank, position in enumerate(order):
        largest = max(largest, min(1.0, (count - rank) * p_values[position]))
        corrected[position] = largest
    return corrected


def _tested(outcomes: Sequence[Outcome], hypothesis: Hypothesis) -> tuple[Estimate, float]:
    first, second = (_scores(outcomes, hypothesis, method) for method in (hypothesis.first, hypothesis.second))
    difference = paired_difference(first, second)
    if difference is None:
        msg = f"{hypothesis.name} has fewer than two cases"
        raise IncompleteRunError(msg)
    differences = np.asarray(first) - np.asarray(second)
    if hypothesis.claim is Claim.BETTER:
        return difference, _better(differences)
    return difference, _equivalent(differences, hypothesis.smallest_effect)


def confirm(plan: Plan, outcomes: Sequence[Outcome]) -> Confirmation:
    """Test each hypothesis of a plan.

    Parameters
    ----------
    plan: Plan
        The plan.
    outcomes: Sequence[Outcome]
        One outcome for each planned case and method.

    Returns
    -------
    Confirmation
        The verdicts in the order of the plan, and the counts.

    """
    check_complete(plan, outcomes)
    tested = [_tested(outcomes, hypothesis) for hypothesis in plan.hypotheses]
    secondary = iter(
        holm([
            p_value
            for hypothesis, (_, p_value) in zip(plan.hypotheses, tested, strict=True)
            if hypothesis.role is Role.SECONDARY
        ]),
    )
    verdicts = []
    for hypothesis, (difference, p_value) in zip(plan.hypotheses, tested, strict=True):
        adjusted = p_value if hypothesis.role is Role.PRIMARY else next(secondary)
        verdicts.append(Verdict(hypothesis, difference, p_value, adjusted, adjusted < 1 - CONFIDENCE))
    counts = []
    for method in plan.methods:
        own = [outcome for outcome in outcomes if outcome.method == method]
        failures = Counter(outcome.failure for outcome in own if outcome.failure)
        counts.append(MethodCount(method, len(own), len(own) - failures.total(), dict(failures)))
    return Confirmation(plan.question, verdicts, counts, list(outcomes))
