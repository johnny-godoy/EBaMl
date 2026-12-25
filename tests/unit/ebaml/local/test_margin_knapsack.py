"""Tests of the search for one margin, against an enumeration of every set and against the MIP solver."""

import itertools

import numpy as np
import pytest

from ebaml.local import margin_knapsack as margin_knapsack_module
from ebaml.local.cost_reduction import reduce_weighted
from ebaml.local.covering_backend import ModelResult, ModelStatus, SolveSettings, build_model
from ebaml.local.covering_problem import MARGIN_EPSILON, Choice, CoveringProblem
from ebaml.local.margin_knapsack import cheapest_of_one_margin
from ebaml.local.ortools_backend import OrToolsBackend


def _random_problem(seed: int, group_count: int = 3, most_alternatives: int = 5) -> CoveringProblem:
    random_generator = np.random.default_rng(seed)
    sizes: list[int] = [0, *random_generator.integers(1, most_alternatives + 1, size=group_count).tolist()]
    # whole numbers make many ties, and the numbers with decimals make few
    decimals = 0 if seed % 2 else 3
    gains = [np.round(random_generator.normal(1, 2, (size, 1)), decimals).tolist() for size in sizes]
    costs = [np.round(random_generator.uniform(0.6, 5, size), decimals).tolist() for size in sizes]
    # the gains have at most 3 decimals and the worst case has 4, so no set reaches a margin of exactly zero
    worst = [-0.5005 - float(np.round(random_generator.uniform(0, 2.2 * group_count), decimals))]
    return CoveringProblem(worst, gains, costs=costs)


def _least_cost(problem: CoveringProblem) -> float | None:
    offered = [
        [None, *(Choice(group, position) for position, _ in enumerate(alternatives))]
        for group, alternatives in enumerate(problem.groups)
    ]
    sets = [[choice for choice in picks if choice is not None] for picks in itertools.product(*offered)]
    return min((problem.cost(choices) for choices in sets if problem.sufficient(choices)), default=None)


def _found(problem: CoveringProblem) -> ModelResult:
    found = cheapest_of_one_margin(problem, epsilon=MARGIN_EPSILON)
    assert found is not None
    return found


def _check_against_enumeration(seed: int) -> ModelStatus:
    problem = _random_problem(seed)
    found, least_cost = _found(problem), _least_cost(problem)
    if least_cost is None:
        assert found.status is ModelStatus.INFEASIBLE, seed
        assert not found.picks
        return found.status
    assert found.status is ModelStatus.OPTIMAL, seed
    assert problem.sufficient(found.picks), seed
    assert len({choice.group for choice in found.picks}) == len(found.picks)
    assert found.picks == sorted(found.picks)
    assert problem.cost(found.picks) == pytest.approx(least_cost), seed
    assert found.objective == pytest.approx(least_cost), seed
    return found.status


def test_the_search_finds_the_cheapest_set_of_an_enumeration() -> None:
    statuses = [_check_against_enumeration(seed) for seed in range(300)]
    assert statuses.count(ModelStatus.INFEASIBLE) > 20
    assert statuses.count(ModelStatus.OPTIMAL) > 200


def test_small_slices_give_the_same_sets(monkeypatch: pytest.MonkeyPatch) -> None:
    whole = [_found(_random_problem(seed)) for seed in range(60)]
    monkeypatch.setattr(margin_knapsack_module, "_SLICE_SETS", 7)
    assert [_found(_random_problem(seed)) for seed in range(60)] == whole


def test_the_search_agrees_with_the_solver_on_large_problems() -> None:
    for seed in range(0, 16, 2):
        problem = _random_problem(seed, group_count=12, most_alternatives=60)
        model = build_model(problem, reduce_weighted(problem, epsilon=MARGIN_EPSILON), epsilon=MARGIN_EPSILON)
        solved = OrToolsBackend().solve(model, SolveSettings(seed=0, time_limit=10.0))
        assert solved.status is ModelStatus.OPTIMAL
        assert problem.cost(_found(problem).picks) == pytest.approx(problem.cost(solved.picks)), seed


def test_a_problem_with_no_gain_has_no_set() -> None:
    problem = CoveringProblem([-1.0], [[[0.0], [-2.0]]], costs=[[1.0, 1.0]])
    assert _found(problem) == ModelResult(ModelStatus.INFEASIBLE)


def test_a_set_that_needs_every_gain_is_found() -> None:
    problem = CoveringProblem([-5.5], [[[1.0], [2.0]], [[3.0]], [[1.0]]], costs=[[1.0, 4.0], [2.0], [9.0]])
    assert _found(problem).picks == [Choice(0, 1), Choice(1, 0), Choice(2, 0)]


def test_the_search_gives_up_on_too_many_sets(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = CoveringProblem([-3.0], [[[2.0], [4.0]], [[2.0]]], costs=[[1.0, 5.0], [2.0]])
    # the first group has one alternative and the empty pick, so it makes two sets
    monkeypatch.setattr(margin_knapsack_module, "_MOST_SETS", 1)
    assert cheapest_of_one_margin(problem, epsilon=0.0) is None
    monkeypatch.undo()
    assert cheapest_of_one_margin(problem, epsilon=0.0) is not None


def test_the_search_gives_up_on_a_margin_that_only_rounding_decides() -> None:
    # the gain is the need itself, and a known set must pass it by more than a rounding
    problem = CoveringProblem([-1.0], [[[1.0]]], costs=[[1.0]])
    assert cheapest_of_one_margin(problem, epsilon=0.0) is None
