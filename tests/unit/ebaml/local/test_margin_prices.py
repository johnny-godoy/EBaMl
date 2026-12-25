"""Tests of the prices of several margins, against an enumeration of every set."""

import itertools
from collections.abc import Sized

import numpy as np
import pytest

from ebaml.local import margin_prices as margin_prices_module
from ebaml.local.covering_problem import MARGIN_EPSILON, Choice, CoveringProblem
from ebaml.local.margin_prices import margin_prices


def _positions(items: Sized) -> range:
    item_count = len(items)
    return range(item_count)


def _random_problem(seed: int) -> CoveringProblem:
    random_generator = np.random.default_rng(seed)
    sizes: list[int] = [3, 0, *random_generator.integers(1, 5, size=2).tolist()]
    # whole numbers make many ties, and the numbers with decimals make few
    decimals = 0 if seed % 2 else 3
    gains = [np.round(random_generator.normal(1, 2, (size, 3)), decimals).tolist() for size in sizes]
    costs = [np.round(random_generator.uniform(0.6, 5, size), decimals).tolist() for size in sizes]
    worst = (-0.5 - np.round(random_generator.uniform(0.5, 4, 3), decimals)).tolist()
    return CoveringProblem(worst, gains, costs=costs)


def _sets(problem: CoveringProblem) -> list[list[Choice]]:
    return [
        choices
        for picks in itertools.product(*([None, *_positions(alternatives)] for alternatives in problem.groups))
        if problem.sufficient(choices := [Choice(group, pick) for group, pick in enumerate(picks) if pick is not None])
    ]


def test_each_set_costs_at_least_the_bound_of_each_alternative_that_it_picks() -> None:
    above_zero = 0
    for seed in range(100):
        problem = _random_problem(seed)
        prices = margin_prices(problem, epsilon=MARGIN_EPSILON)
        rows = {choice: row for row, choice in enumerate(problem.choices_of(_positions(problem.gain_rows)))}
        sets = _sets(problem)
        for choices in sets:
            bounds = [prices.lower_bound, *(prices.lower_bound + prices.excess[rows[choice]] for choice in choices)]
            assert problem.cost(choices) >= max(bounds) - 1e-9, seed
        above_zero += bool(sets) and prices.lower_bound > 0
        if sets:
            best = min(sets, key=problem.cost)
            assert {rows[choice] for choice in best} <= set(prices.within(problem.cost(best)).tolist()), seed
    assert above_zero > 30


def test_the_bound_comes_close_to_the_cost_of_the_relaxation() -> None:
    # one margin needs 2 of a gain of 1 for a cost of 3, and the other one 4 for a cost of 5: the bound is 6 + 20
    problem = CoveringProblem(
        [-2.0, -4.0],
        [*([[[1.0, 0.0]]] * 3), *([[[0.0, 1.0]]] * 5)],
        costs=[*([[3.0]] * 3), *([[5.0]] * 5)],
    )
    prices = margin_prices(problem, epsilon=0.0)
    assert prices.lower_bound == pytest.approx(26.0, rel=0.02)
    assert prices.lower_bound <= 26.0 + 1e-9


def test_the_closest_alternatives_come_in_the_order_of_the_rows() -> None:
    prices = margin_prices_module.MarginPrices(1.0, np.array([3.0, 0.0, 2.0, 0.0]))
    assert prices.closest(3).tolist() == [1, 2, 3]
    assert prices.closest(9).tolist() == [0, 1, 2, 3]
    assert prices.within(3.0).tolist() == [1, 2, 3]
    assert prices.within(1.0).tolist() == [1, 3]


def test_a_search_that_ends_early_gives_a_true_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(margin_prices_module, "_MOST_STEPS", 3)
    for seed in range(50):
        problem = _random_problem(seed)
        prices = margin_prices(problem, epsilon=MARGIN_EPSILON)
        assert all(problem.cost(choices) >= prices.lower_bound - 1e-9 for choices in _sets(problem)), seed


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("gain", [1.0, 1.0 + 1e-15])
def test_the_search_ends_when_the_cheapest_picks_reach_each_margin_exactly(gain: float) -> None:
    # the step was the bound over the squared distance to the margins, so a distance of zero gave infinite prices
    problem = CoveringProblem([-1.0, -1.0], [[[gain, 0.0]], [[0.0, 1.0]]], costs=[[2.0], [3.0]])
    prices = margin_prices(problem, epsilon=0.0)
    assert 0.0 < prices.lower_bound <= 5.0 + 1e-9
