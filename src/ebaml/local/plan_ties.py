"""The choice between plans that cost the same.

Two bins can cost the same, and then two plans are equally cheap. The solver returns any of them, but they differ in
how far they pass the decision, and in how well the training data supports their scores. A model that is fitted again
moves the scores, so the plan with room to spare is the better advice.

``settle_ties`` moves one pick at a time to an alternative that costs no more and leaves a larger *steady* margin: the
margin after each score moves against the plan by ``REFIT_DEVIATIONS`` standard deviations. The plan stays a cheapest
plan. The steady margin is an estimate: it promises nothing about a new fit.
"""

import math
from collections.abc import Sequence

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.local.covering_problem import Choice, Cover, CoveringProblem

# An EBM stores the standard deviation of its scores over the outer bags, and each bag leaves out 15 % of the rows. The
# jackknife with groups left out scales such a deviation by sqrt(85 / 15) to that of a new sample. 1.96 of these
# deviations cover 95 % of the new fits.
REFIT_DEVIATIONS = 1.96 * math.sqrt(85 / 15)


@attrs.frozen
class _Alternatives:
    """Every alternative of a problem: its pick, its cost, and its gain for each steady margin."""

    choices: list[Choice]
    groups: npt.NDArray[np.intp]
    costs: npt.NDArray[np.float64]
    steady_gains: npt.NDArray[np.float64]

    @classmethod
    def of(cls, problem: CoveringProblem, steady: CoveringProblem) -> "_Alternatives":
        """List the alternatives of a problem.

        Returns
        -------
        _Alternatives
            The alternatives, group by group.

        """
        choices = [
            Choice(group, position)
            for group, alternatives in enumerate(problem.groups)
            for position, _ in enumerate(alternatives)
        ]
        return cls(
            choices,
            np.array([choice.group for choice in choices], dtype=np.intp),
            np.array([problem.cost([choice]) for choice in choices], dtype=float),
            np.array([steady.groups[choice.group][choice.alternative] for choice in choices], dtype=float),
        )


def settle_ties(problem: CoveringProblem, steady: CoveringProblem, cover: Cover) -> Cover:
    """Move picks to alternatives that cost no more, while the steady margin grows.

    Parameters
    ----------
    problem: CoveringProblem
        The problem that ``cover`` solves.
    steady: CoveringProblem
        The same groups, with the gains and the worst cases at ``REFIT_DEVIATIONS`` standard deviations.
    cover: Cover
        The answer of a solver.

    Returns
    -------
    Cover
        As many picks at a cost that is no higher, by group, with the status of ``cover``. Kernel K7 certifies each
        move, so a problem outside the proved range keeps its picks. No single move improves the result further.

    """
    alternatives = _Alternatives.of(problem, steady)
    choices = list(cover.choices)
    moved = bool(choices)
    while moved:
        moved = False
        for index, choice in enumerate(choices):
            best = _steadiest(problem, steady, alternatives, choices, index)
            if best != choice:
                choices[index] = best
                moved = True
    choices.sort()
    return attrs.evolve(cover, choices=choices, guaranteed_margin=min(problem.margins(choices)))


def _steadiest(
    problem: CoveringProblem,
    steady: CoveringProblem,
    alternatives: _Alternatives,
    choices: Sequence[Choice],
    index: int,
) -> Choice:
    """Find the best alternative of one pick while the other picks stay.

    Returns
    -------
    Choice
        The alternative, or the pick itself if no other alternative has a larger steady margin.

    """
    others = [*choices[:index], *choices[index + 1 :]]
    margins = (np.array(steady.margins(others)) + alternatives.steady_gains).min(axis=1)
    current = alternatives.choices.index(choices[index])
    better = (
        (alternatives.costs <= alternatives.costs[current])
        & (margins > margins[current])
        & ~np.isin(alternatives.groups, [other.group for other in others])
    )
    candidates = np.flatnonzero(better)
    for candidate in candidates[np.argsort(-margins[candidates], kind="stable")].tolist():
        choice: Choice = alternatives.choices[candidate]
        check = problem.check([*others, choice])
        if check.sufficient and check.certified and check.in_proved_range:
            return choice
    return choices[index]
