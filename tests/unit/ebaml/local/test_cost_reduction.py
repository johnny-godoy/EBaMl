"""Tests of the reduction of a covering problem with costs."""

import itertools

import numpy as np
import pytest

from ebaml.local.cost_reduction import frontier, reduce_weighted
from ebaml.local.covering_problem import MARGIN_EPSILON, Choice, CoveringProblem, reduce_problem
from ebaml.local.covering_solvers import MipCover


def _cheapest_cost(problem: CoveringProblem, offered: list[list[int]]) -> float | None:
    """Try every set of the offered alternatives.

    Returns
    -------
    float | None
        The smallest cost of a sufficient set, or None if there is none.

    """
    costs = [
        problem.cost(choices)
        for picks in itertools.product(*([None, *alternatives] for alternatives in offered))
        if len(choices := [Choice(group, pick) for group, pick in enumerate(picks) if pick is not None])
        <= (problem.max_changes or len(offered))
        and problem.sufficient(choices)
    ]
    return min(costs, default=None)


def _every(problem: CoveringProblem) -> list[list[int]]:
    return [[position for position, _ in enumerate(alternatives)] for alternatives in problem.groups]


def _random_problem(seed: int, *, margins: int = 1, cap: int | None = None) -> CoveringProblem:
    random_generator = np.random.default_rng(seed)
    sizes: list[int] = random_generator.integers(0, 6, size=random_generator.integers(1, 5)).tolist()
    # whole numbers make many ties, and the numbers with decimals make few
    decimals = 0 if seed % 2 else 3
    gains = [np.round(random_generator.normal(1, 2, (size, margins)), decimals).tolist() for size in sizes]
    costs = [np.round(random_generator.uniform(0.6, 5, size), decimals).tolist() for size in sizes]
    worst = (-0.5 - np.round(random_generator.uniform(0.5, 6, margins), decimals)).tolist()
    return CoveringProblem(worst, gains, costs=costs, max_changes=cap)


@pytest.mark.parametrize(("margins", "cap"), [(1, None), (1, 1), (1, 2), (2, None), (3, 2)])
@pytest.mark.parametrize("first_seed", [0, 100])
def test_the_reduction_keeps_the_smallest_cost(margins: int, cap: int | None, first_seed: int) -> None:
    removed = 0
    for seed in range(first_seed, first_seed + 100):
        problem = _random_problem(seed, margins=margins, cap=cap)
        kept = reduce_weighted(problem, epsilon=MARGIN_EPSILON)
        assert _cheapest_cost(problem, kept) == pytest.approx(_cheapest_cost(problem, _every(problem))), seed
        removed += sum(map(len, _every(problem))) - sum(map(len, kept))
    assert removed > 50


@pytest.mark.parametrize(
    ("gains", "costs", "kept"),
    [
        # costs no more and gains no less, so the other one goes
        ([[2.0, 1.5]], [[1.0, 2.0]], [[0]]),
        ([[1.5, 2.0]], [[1.0, 1.0]], [[1]]),
        # of two equal alternatives, the first one stays
        ([[2.0, 2.0]], [[1.0, 1.0]], [[0]]),
        # an alternative with no gain never helps
        ([[2.0, 0.0, -1.0]], [[3.0, 1.0, 1.0]], [[0]]),
        # a cheap pick that is not enough alone and the pick that is enough: the known set costs 2, so 9 is too much
        ([[2.0], [2.0]], [[2.0], [9.0]], [[0], []]),
        # equal costs in two groups: both are part of a cheapest set
        ([[2.0], [2.0]], [[2.0], [2.0]], [[0], [0]]),
        # no set is sufficient, and the solver proves it from the largest gains
        ([[0.25, 0.5], [0.25]], [[1.0, 2.0], [1.0]], [[0, 1], [0]]),
        # a group with no alternative
        ([[], [2.0]], [[], [1.0]], [[], [0]]),
        # the positions stay in order, also if a later one is cheaper
        ([[2.0, 0.75], [0.5]], [[3.0, 1.0], [1.9]], [[0, 1], [0]]),
    ],
)
def test_the_rules_remove_what_no_cheapest_set_needs(
    gains: list[list[float]],
    costs: list[list[float]],
    kept: list[list[int]],
) -> None:
    problem = CoveringProblem([-1.0], [[[gain] for gain in group] for group in gains], costs=costs)
    assert reduce_weighted(problem, epsilon=0.0) == kept


def test_the_reduction_asks_for_the_margin_of_the_solver() -> None:
    """A set that reaches the need but not the epsilon of the solver must not remove the set that reaches both."""
    problem = CoveringProblem([-1.0], [[[1.0 + 1e-8], [2.0]]], costs=[[1.0, 5.0]])
    assert reduce_weighted(problem, epsilon=0.0) == [[0]]
    assert reduce_weighted(problem, epsilon=1e-6) == [[0, 1]]


def test_a_known_set_above_the_cap_removes_nothing() -> None:
    """Two cheap picks cost 2, but a cap of 1 forbids them, so the pick of 5 must stay."""
    gains, costs = [[[0.6]], [[0.6]], [[2.0]]], [[1.0], [1.0], [5.0]]
    assert reduce_weighted(CoveringProblem([-1.0], gains, costs=costs), epsilon=0.0) == [[0], [0], []]
    assert reduce_weighted(CoveringProblem([-1.0], gains, costs=costs, max_changes=1), epsilon=0.0) == [[0], [0], [0]]


def test_a_problem_with_two_margins_loses_only_the_alternatives_that_another_one_beats() -> None:
    gains = [[[2.0, 1.0], [1.0, 2.0], [1.0, 1.0]], [[5.0, 5.0]]]
    problem = CoveringProblem([-1.0, -1.0], gains, costs=[[1.0, 1.0, 1.0], [99.0]])
    assert reduce_weighted(problem, epsilon=0.0) == [[0, 1], [0]]


def test_a_problem_with_a_cap_and_no_costs_counts_each_pick_as_one() -> None:
    problem = CoveringProblem([-1.0], [[[2.0], [1.5]]], max_changes=1)
    assert reduce_weighted(problem, epsilon=0.0) == [[0]]


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_the_reduction_does_not_depend_on_the_size_of_the_numbers(scale: float) -> None:
    gains = [[[scale * gain] for gain in group] for group in ([0.6, 2.0, 1.0], [0.6, 0.1])]
    problem = CoveringProblem([-scale], gains, costs=[[1.0, 9.0, 3.0], [1.0, 0.1]])
    assert _cheapest_cost(problem, reduce_weighted(problem, epsilon=MARGIN_EPSILON)) == pytest.approx(2.0)


def test_the_solver_finds_the_cheapest_set_of_the_full_problem() -> None:
    for seed in range(60):
        problem = _random_problem(seed)
        cover = MipCover().solve(problem, seed=0)
        cost = None if cover is None else problem.cost(cover.choices)
        assert cost == pytest.approx(_cheapest_cost(problem, _every(problem))), seed


@pytest.mark.parametrize(
    ("gains", "costs", "kept"),
    [
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0, 1, 2]),
        # the order of the positions does not follow the order of the costs
        ([3.0, 1.0, 2.0], [3.0, 1.0, 2.0], [0, 1, 2]),
        # the first one costs no more and gains more
        ([3.0, 2.0], [1.0, 1.0], [0]),
        ([2.0, 3.0], [1.0, 1.0], [1]),
        # of two equal alternatives, the first one stays
        ([2.0, 2.0], [1.0, 1.0], [0]),
        # a small gain is a gain, and no gain is none
        ([0.5, 0.0, -1.0], [2.0, 1.0, 0.5], [0]),
        ([], [], []),
    ],
)
def test_the_frontier_keeps_each_alternative_that_no_other_one_beats(
    gains: list[float],
    costs: list[float],
    kept: list[int],
) -> None:
    assert frontier(np.array(gains), np.array(costs)).tolist() == kept


def test_the_frontier_keeps_the_alternatives_that_the_kernel_keeps() -> None:
    random_generator = np.random.default_rng(0)
    for _ in range(50):
        # few values, so that many alternatives tie
        gains, costs = random_generator.integers(-2, 6, (2, 12)).astype(float)
        rows = [[gain, -cost] for gain, cost in zip(gains.tolist(), costs.tolist(), strict=True)]
        ((*kept,),) = reduce_problem(CoveringProblem([-1.0, 0.0], [rows]))
        positive = [position for position in kept if gains[position] > 0]
        assert frontier(gains, costs).tolist() == positive
