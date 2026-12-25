"""Tests of the reduction of the atoms of a plan, against an enumeration of every plan."""

import itertools

import numpy as np
import numpy.typing as npt
import pytest

from ebaml.local import pair_elimination, pair_reduction
from ebaml.local.pair_elimination import PairNumbers, PairSum
from ebaml.local.pair_reduction import PlanProblem, atoms_of_cheapest_plans

PAIRS = [(0, 1), (1, 2), (3, 2)]


def _problem(seed: int, cap: int | None, offset: float) -> PlanProblem:
    random_generator = np.random.default_rng(seed)
    sizes: list[int] = random_generator.integers(2, 6, size=4).tolist()
    # whole numbers make plans of equal cost common in the even seeds
    decimals = 0 if seed % 2 == 0 else 3
    costs: list[npt.NDArray[np.float64]] = [
        np.round(random_generator.uniform(0.6, 5, size), decimals) for size in sizes
    ]
    for feature_costs in costs:
        feature_costs[0] = 0.0
    shortfall = PairSum(
        offset,
        [np.round(random_generator.normal(0, 2, size), decimals) for size in sizes],
        [
            PairNumbers(first, second, np.round(random_generator.normal(0, 1, (sizes[first], sizes[second])), decimals))
            for first, second in PAIRS
        ],
    )
    return PlanProblem(costs, [np.arange(size) > 0 for size in sizes], shortfall, cap)


def _cheapest(problem: PlanProblem, offered: list[npt.NDArray[np.intp]]) -> float | None:
    costs = [
        problem.cost(selection)
        for selection in itertools.product(*(positions.tolist() for positions in offered))
        if problem.shortfall.total(selection) <= 0 and problem.keeps_the_cap(selection)
    ]
    return min(costs, default=None)


def _everything(problem: PlanProblem) -> list[npt.NDArray[np.intp]]:
    return [np.arange(len(costs), dtype=np.intp) for costs in problem.costs]


@pytest.mark.parametrize("cap", [None, 1, 2])
@pytest.mark.parametrize("offset", [2.0, 6.0, 12.0])
def test_the_atoms_that_stay_hold_every_cheapest_plan(cap: int | None, offset: float) -> None:
    for seed in range(60):
        problem = _problem(seed, cap, offset)
        kept = atoms_of_cheapest_plans(problem)
        cheapest = _cheapest(problem, _everything(problem))
        assert _cheapest(problem, kept) == (None if cheapest is None else pytest.approx(cheapest)), seed
        for selection in itertools.product(*(positions.tolist() for positions in _everything(problem))):
            is_plan = problem.shortfall.total(selection) <= 0 and problem.keeps_the_cap(selection)
            if is_plan and cheapest is not None and problem.cost(selection) <= cheapest:
                assert all(choice in positions for choice, positions in zip(selection, kept, strict=True)), seed


def test_the_reduction_removes_most_of_the_atoms() -> None:
    problems = [_problem(seed, None, 6.0) for seed in range(60)]
    offered = sum(len(positions) for problem in problems for positions in _everything(problem))
    kept = sum(len(positions) for problem in problems for positions in atoms_of_cheapest_plans(problem))
    assert kept < offered / 2


def _small(costs: list[list[float]], gains: list[list[float]], need: float, cap: int | None = None) -> PlanProblem:
    arrays = [np.array([0.0, *feature_costs]) for feature_costs in costs]
    shortfall = PairSum(need, [np.array([0.0, *(-gain for gain in group)]) for group in gains], [])
    return PlanProblem(arrays, [array > 0 for array in arrays], shortfall, cap)


@pytest.mark.parametrize(
    ("problem", "kept"),
    [
        # the instance already reaches the claim, so there is nothing to search
        (_small([[1.0]], [[2.0]], 0.0), [[0, 1]]),
        # no plan reaches the claim, and the solver proves it
        (_small([[1.0]], [[2.0]], 3.0), [[0, 1]]),
        # a plan that reaches the claim exactly counts
        (_small([[1.0, 9.0]], [[2.0, 3.0]], 2.0), [[1]]),
        # equal costs in two features: both are part of a cheapest plan
        (_small([[2.0], [2.0]], [[2.0], [2.0]], 2.0), [[0, 1], [0, 1]]),
        # two cheap changes cost 2, but a cap of 1 forbids them, so the change of 5 must stay
        (_small([[1.0], [1.0], [5.0]], [[0.6], [0.6], [2.0]], 1.0), [[1], [1], [0]]),
        (_small([[1.0], [1.0], [5.0]], [[0.6], [0.6], [2.0]], 1.0, cap=1), [[0, 1], [0, 1], [0, 1]]),
    ],
)
def test_the_rule_removes_what_no_cheapest_plan_needs(problem: PlanProblem, kept: list[list[int]]) -> None:
    assert [positions.tolist() for positions in atoms_of_cheapest_plans(problem)] == kept


def test_a_cap_that_the_known_plan_breaks_removes_nothing_that_a_plan_needs() -> None:
    capped = _small([[1.0], [1.0], [5.0]], [[0.6], [0.6], [2.0]], 1.0, cap=1)
    assert capped.keeps_the_cap([1, 0, 0])
    assert not capped.keeps_the_cap([1, 1, 0])
    assert capped.cost([1, 1, 1]) == pytest.approx(7.0)


def test_a_sum_that_does_not_fit_keeps_every_atom(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = _small([[1.0, 9.0]], [[2.0, 3.0]], 2.0)
    monkeypatch.setattr(pair_elimination, "LARGEST_TABLE", 0)
    assert [positions.tolist() for positions in atoms_of_cheapest_plans(problem)] == [[0, 1, 2]]


def test_the_other_prices_remove_atoms_that_the_best_price_keeps(monkeypatch: pytest.MonkeyPatch) -> None:
    problems = [_problem(seed, None, 6.0) for seed in range(60)]
    every_price = sum(len(positions) for problem in problems for positions in atoms_of_cheapest_plans(problem))
    monkeypatch.setattr(pair_reduction, "_PRICE_SHARES", (1.0,))
    one_price = sum(len(positions) for problem in problems for positions in atoms_of_cheapest_plans(problem))
    assert every_price < one_price


def test_a_price_search_that_ends_early_keeps_every_cheapest_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pair_reduction, "_MOST_PRICES", 1)
    for seed in range(30):
        problem = _problem(seed, None, 6.0)
        cheapest = _cheapest(problem, _everything(problem))
        found = _cheapest(problem, atoms_of_cheapest_plans(problem))
        assert found == (None if cheapest is None else pytest.approx(cheapest)), seed
