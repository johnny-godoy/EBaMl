"""Tests for the covering problem: the check of a set, its properties, the result and the reduction."""

import pytest
from hypothesis import given, settings

from ebaml.core.exceptions import UnprovenInputWarning
from ebaml.local.covering_problem import (
    Choice,
    Cover,
    CoveringProblem,
    make_cover,
    make_weighted_cover,
    reduce_problem,
)
from ebaml.local.minimality import MinimalityStatus
from tests.unit.ebaml.local.conftest import ProblemParts, oracle_size, problem_parts


def test_a_margin_of_exactly_zero_is_not_sufficient() -> None:
    # a logit of zero is not the positive class, so the check uses a strict inequality
    problem = CoveringProblem([-1.0, -1.0], [[[2.0, 1.0]], [[0.0, 2.0]]])
    assert problem.margins([Choice(0, 0)]) == [1.0, 0.0]
    assert not problem.sufficient([Choice(0, 0)])
    assert problem.sufficient([Choice(0, 0), Choice(1, 0)])


def test_the_monotone_flag_needs_one_alternative_and_no_negative_gain() -> None:
    assert CoveringProblem([-1.0], [[[1.0]], [[0.0]]]).monotone
    assert not CoveringProblem([-1.0], [[[1.0], [2.0]]]).monotone
    assert not CoveringProblem([-1.0], [[[-1.0]]]).monotone


def test_every_group_skips_a_group_with_no_alternative() -> None:
    assert CoveringProblem([-0.5], [[], [[1.0]]]).every_group == [Choice(1, 0)]


def test_the_scale_of_a_margin_is_its_largest_absolute_number() -> None:
    problem = CoveringProblem([-3.0, 0.0], [[[1.0, 0.0]], [[-5.0, 0.0]]])
    assert problem.scales == [5.0, 1.0]


def test_a_cover_reaching_its_bound_is_the_smallest_set() -> None:
    problem = CoveringProblem([-1.0], [[[2.0]], [[3.0]]])
    one = make_cover(problem, [Choice(1, 0)], 1, proved=False)
    assert one == Cover([Choice(1, 0)], 2.0, 1, MinimalityStatus.AT_LOWER_BOUND)
    two = make_cover(problem, [Choice(1, 0), Choice(0, 0)], 1, proved=False)
    assert two == Cover([Choice(0, 0), Choice(1, 0)], 4.0, 1, MinimalityStatus.UNPROVED)


@pytest.mark.parametrize(
    ("size", "proved", "status"),
    [
        (2, False, MinimalityStatus.UNPROVED),
        (2, True, MinimalityStatus.SOLVER_PROOF),
        # a size at the bound needs no proof of the solver, and the proof adds nothing to it
        (1, False, MinimalityStatus.AT_LOWER_BOUND),
        (1, True, MinimalityStatus.AT_LOWER_BOUND),
    ],
)
def test_the_status_of_a_cover_names_the_reason_for_its_claim(
    size: int,
    *,
    proved: bool,
    status: MinimalityStatus,
) -> None:
    problem = CoveringProblem([-1.0], [[[2.0]], [[3.0]]])
    choices = [Choice(1, 0), Choice(0, 0)][:size]
    assert make_cover(problem, choices, 1, proved=proved).minimality is status


def _reduced(problem: CoveringProblem) -> CoveringProblem:
    kept = reduce_problem(problem)
    return CoveringProblem(
        problem.worst,
        [[problem.groups[group][index] for index in indices] for group, indices in enumerate(kept)],
    )


@settings(max_examples=100, deadline=None)
@given(parts=problem_parts(max_groups=5))
def test_the_reduction_keeps_the_smallest_size(parts: ProblemParts) -> None:
    problem = CoveringProblem(*parts)
    assert oracle_size(_reduced(problem)) == oracle_size(problem)


def test_the_reduction_keeps_the_only_alternative_that_meets_a_margin() -> None:
    problem = CoveringProblem([-1.5, -1.5], [[[2.0, 0.0], [1.0, 0.0]], [[0.0, 2.0]]])
    assert reduce_problem(problem) == [[0], [0]]


def test_the_reduction_keeps_the_first_of_two_equal_alternatives_of_a_group() -> None:
    assert reduce_problem(CoveringProblem([-0.5], [[[1.0], [1.0], [0.5]]])) == [[0]]


def test_the_reduction_keeps_two_groups_with_equal_gains() -> None:
    # Both features are needed: a removal of one, as a dominance across groups would do, leaves no sufficient set.
    problem = CoveringProblem([-1.5], [[[1.0]], [[1.0]]])
    assert reduce_problem(problem) == [[0], [0]]
    assert oracle_size(problem) == 2


def test_the_reduction_removes_the_alternatives_with_no_positive_gain() -> None:
    assert reduce_problem(CoveringProblem([-0.5, -0.5], [[[0.0, 0.0], [-1.0, 0.0]], [[2.0, -1.0]]])) == [[], [0]]


def test_the_reduction_gives_each_group_its_own_positions_around_an_empty_group() -> None:
    problem = CoveringProblem([-0.5], [[[1.0], [2.0]], [], [[0.0], [3.0]]])
    assert reduce_problem(problem) == [[1], [], [1]]


def test_the_reduction_of_a_problem_with_no_group_is_empty() -> None:
    assert reduce_problem(CoveringProblem([-0.5], [])) == []


def test_the_check_rejects_an_alternative_that_its_group_does_not_have() -> None:
    problem = CoveringProblem([-1.0], [[[2.0]], [[1.0]]])
    with pytest.raises(IndexError, match="Group 0 has no alternative 1"):
        problem.check([Choice(0, 1)])


def test_the_check_reads_the_row_of_an_alternative_after_a_group_of_several() -> None:
    problem = CoveringProblem([-1.0], [[[0.5], [0.25]], [], [[2.0]]])
    assert problem.margins([Choice(2, 0), Choice(0, 1)]) == [1.25]


def test_a_cover_whose_margin_is_inside_the_error_bound_is_a_float_near_tie() -> None:
    problem = CoveringProblem([-1.0], [[[1.0 + 2.0**-52]]])
    assert make_cover(problem, [Choice(0, 0)], 1, proved=True).minimality is MinimalityStatus.FLOAT_NEAR_TIE


def test_a_weighted_cover_whose_margin_is_inside_the_error_bound_is_a_float_near_tie() -> None:
    problem = CoveringProblem([-1.0], [[[1.0 + 2.0**-52]]], max_changes=1)
    cover = make_weighted_cover(problem, [Choice(0, 0)], proved=True)
    assert cover.minimality is MinimalityStatus.FLOAT_NEAR_TIE


@pytest.mark.parametrize("weighted", [False, True])
def test_a_cover_with_a_gain_outside_the_proved_range_is_not_called_a_near_tie(
    monkeypatch: pytest.MonkeyPatch,
    *,
    weighted: bool,
) -> None:
    monkeypatch.setenv("EBAML_UNPROVEN_INPUTS", "warn")
    problem = CoveringProblem([-1.0], [[[2.0**901]]], max_changes=1)
    with pytest.warns(UnprovenInputWarning, match="covering problem"):
        cover = (
            make_weighted_cover(problem, [Choice(0, 0)], proved=True)
            if weighted
            else make_cover(problem, [Choice(0, 0)], 1, proved=True)
        )
    assert cover.minimality is MinimalityStatus.INPUT_OUTSIDE_PROVED_RANGE


def test_the_removal_pass_returns_the_kept_choices_in_their_order() -> None:
    problem = CoveringProblem([-1.0, -1.0], [[[2.0, 0.0], [0.5, 0.5]], [[0.0, 2.0]], [[1.5, 1.5]]])
    assert problem.prune([Choice(2, 0), Choice(0, 0), Choice(1, 0)]) == [Choice(2, 0)]
    assert problem.prune([Choice(0, 0), Choice(1, 0), Choice(2, 0)]) == [Choice(0, 0), Choice(1, 0)]


def test_the_removal_pass_rejects_an_alternative_that_its_group_does_not_have() -> None:
    with pytest.raises(IndexError, match="Group 1 has no alternative 3"):
        CoveringProblem([-1.0], [[[2.0]], [[1.0]]]).prune([Choice(1, 3)])


def test_the_rows_of_a_problem_name_the_group_and_the_cost_of_each_alternative() -> None:
    groups = [[[1.0, 2.0], [3.0, 4.0]], [], [[5.0, 6.0]]]
    problem = CoveringProblem([-1.0, -1.0], groups, costs=[[0.5, 0.25], [], [2.0]])
    assert problem.gain_rows.tolist() == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    assert problem.group_rows.tolist() == [0, 0, 2]
    assert problem.cost_rows.tolist() == [0.5, 0.25, 2.0]
    assert problem.choices_of([2, 1, 0]) == [Choice(2, 0), Choice(0, 1), Choice(0, 0)]
    assert problem.choices_of([]) == []
    assert CoveringProblem([-1.0, -1.0], groups).cost_rows.tolist() == [1.0, 1.0, 1.0]
