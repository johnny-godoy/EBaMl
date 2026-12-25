"""Tests of the choice between plans that cost the same."""

import math
from itertools import starmap

import numpy as np
import pytest

from ebaml.local.covering_problem import Choice, Cover, CoveringProblem, make_weighted_cover
from ebaml.local.minimality import MinimalityStatus
from ebaml.local.plan_ties import REFIT_DEVIATIONS, settle_ties


def _settle(problem: CoveringProblem, steady: CoveringProblem, *picks: tuple[int, int]) -> Cover:
    cover = make_weighted_cover(problem, list(starmap(Choice, picks)), proved=True)
    return settle_ties(problem, steady, cover)


def test_the_steady_margin_scales_the_deviation_of_the_bags_to_a_new_sample() -> None:
    assert pytest.approx(1.96 * math.sqrt(17 / 3)) == REFIT_DEVIATIONS


@pytest.mark.parametrize(
    ("costs", "steady", "expected"),
    [
        # the third bin costs the same and has the largest steady margin
        ([1.0, 1.0, 1.0], [0.1, 0.3, 0.6], 2),
        # it costs more, so the second bin wins
        ([1.0, 1.0, 1.1], [0.1, 0.3, 0.6], 1),
        # a cheaper bin is welcome
        ([1.0, 0.9, 1.1], [0.1, 0.3, 0.6], 1),
        # the bin of the solver has the largest steady margin
        ([1.0, 1.0, 1.0], [0.9, 0.3, 0.6], 0),
        # equal steady margins move nothing
        ([1.0, 1.0, 1.0], [0.3, 0.3, 0.3], 0),
    ],
)
def test_a_pick_moves_to_the_steadiest_bin_that_costs_no_more(
    costs: list[float],
    steady: list[float],
    expected: int,
) -> None:
    """Bug: on LendingClub, a new fit rejected plans that had an equally cheap plan with a larger margin."""
    problem = CoveringProblem([-1.0], [[[1.5], [1.7], [2.0]]], costs=[costs])
    cover = _settle(problem, CoveringProblem([-1.0], [[[gain] for gain in steady]]), (0, 0))
    assert cover.choices == [Choice(0, expected)]
    assert cover.guaranteed_margin == pytest.approx([0.5, 0.7, 1.0][expected])
    assert cover.minimality is MinimalityStatus.SOLVER_PROOF


def test_a_move_must_keep_the_decision_of_the_plan() -> None:
    problem = CoveringProblem([-1.0], [[[1.5], [0.9], [1.0], [1.2]]], costs=[[1.0] * 4])
    steady = CoveringProblem([-1.0], [[[0.1], [0.9], [0.8], [0.7]]])
    assert _settle(problem, steady, (0, 0)).choices == [Choice(0, 3)]


def test_a_pick_can_move_to_a_feature_that_the_plan_does_not_change() -> None:
    problem = CoveringProblem([-2.0], [[[1.5]], [[1.5]], [[1.5]]], costs=[[1.0], [1.0], [1.0]])
    steady = CoveringProblem([-2.0], [[[0.1]], [[0.5]], [[0.9]]])
    # the picks come back by group, and no feature changes twice
    assert _settle(problem, steady, (0, 0), (2, 0)).choices == [Choice(1, 0), Choice(2, 0)]


def test_the_smallest_steady_margin_decides() -> None:
    problem = CoveringProblem([-1.0, -1.0], [[[2.0, 2.0]] * 3], costs=[[1.0] * 3])
    steady = CoveringProblem([-1.0, -1.0], [[[1.0, 1.0], [5.0, 0.5], [1.2, 1.1]]])
    assert _settle(problem, steady, (0, 0)).choices == [Choice(0, 2)]


def test_the_picks_move_until_no_move_helps() -> None:
    """The first pick can move only after the second one gives more room."""
    problem = CoveringProblem([-3.0], [[[2.0], [1.0]], [[1.5], [2.5]]], costs=[[1.0, 1.0], [1.0, 1.0]])
    steady = CoveringProblem([-3.0], [[[0.5], [0.8]], [[0.5], [0.7]]])
    assert _settle(problem, steady, (0, 0), (1, 0)).choices == [Choice(0, 1), Choice(1, 1)]


def test_an_empty_plan_stays_empty() -> None:
    problem = CoveringProblem([1.0], [[[1.0]]], costs=[[1.0]])
    cover = _settle(problem, problem)
    assert (cover.choices, cover.guaranteed_margin) == ([], 1.0)
    without_groups = CoveringProblem([1.0], [], costs=[])
    assert _settle(without_groups, without_groups).choices == []


def test_no_pick_moves_to_a_margin_that_the_kernel_does_not_certify() -> None:
    problem = CoveringProblem([-1.0], [[[1.5], [1.0 + 1e-15]]], costs=[[1.0, 1.0]])
    steady = CoveringProblem([-1.0], [[[0.1], [0.9]]])
    assert problem.check([Choice(0, 1)]).sufficient
    assert not problem.check([Choice(0, 1)]).certified
    assert _settle(problem, steady, (0, 0)).choices == [Choice(0, 0)]


def test_the_moves_never_raise_the_cost_or_lower_the_steady_margin() -> None:
    random_generator = np.random.default_rng(0)
    moved = 0
    for _ in range(100):
        gains = random_generator.normal(1, 1, (3, 4, 1))
        problem = CoveringProblem(
            [-1.0],
            gains.tolist(),
            costs=random_generator.integers(1, 3, (3, 4)).astype(float).tolist(),
        )
        steady = CoveringProblem([-1.0], (gains - random_generator.exponential(1, (3, 4, 1))).tolist())
        picks = [Choice(group, int(gains[group].argmax())) for group in (0, 1)]
        if not problem.sufficient(picks):
            continue
        cover = settle_ties(problem, steady, make_weighted_cover(problem, picks, proved=False))
        assert problem.sufficient(cover.choices)
        assert problem.cost(cover.choices) <= problem.cost(picks)
        assert steady.margins(cover.choices) >= steady.margins(picks)
        moved += cover.choices != picks
    assert moved > 20
