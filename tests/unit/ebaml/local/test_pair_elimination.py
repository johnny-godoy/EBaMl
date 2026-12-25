"""Tests of the elimination of features, against an enumeration of every assignment."""

import itertools
from collections.abc import Iterator

import numpy as np
import pytest

from ebaml.local import pair_elimination
from ebaml.local.pair_elimination import PairNumbers, PairSum

# the features of each pair term: none, a path, a star, a triangle, the pairs of four features, two components, and a
# term whose first feature comes after its second one
SHAPES: list[list[tuple[int, int]]] = [
    [],
    [(0, 1), (1, 2), (2, 3)],
    [(1, 0), (1, 2), (3, 1)],
    [(0, 1), (1, 2), (2, 0)],
    list(itertools.combinations(range(4), 2)),
    [(3, 0), (2, 1)],
]


def _random_sum(seed: int, shape: list[tuple[int, int]]) -> PairSum:
    random_generator = np.random.default_rng(seed)
    sizes: list[int] = random_generator.integers(1, 5, size=4).tolist()
    # whole numbers make ties common in the even seeds
    decimals = 0 if seed % 2 == 0 else 3
    return PairSum(
        round(random_generator.normal(), decimals),
        [np.round(random_generator.normal(0, 2, size), decimals) for size in sizes],
        [
            PairNumbers(first, second, np.round(random_generator.normal(0, 2, (sizes[first], sizes[second])), decimals))
            for first, second in shape
        ],
    )


def _assignments(numbers: PairSum) -> Iterator[tuple[int, ...]]:
    return itertools.product(*([position for position, _ in enumerate(values)] for values in numbers.singles))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", range(6))
def test_the_lowest_assignment_has_the_lowest_sum_of_all(seed: int, shape: list[tuple[int, int]]) -> None:
    numbers = _random_sum(seed, shape)
    assert numbers.total(numbers.lowest()) == pytest.approx(min(map(numbers.total, _assignments(numbers))))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", range(6))
def test_the_lowest_sum_with_each_choice_is_that_of_the_enumeration(seed: int, shape: list[tuple[int, int]]) -> None:
    numbers = _random_sum(seed, shape)
    for feature, lowest in enumerate(numbers.lowest_with_each()):
        expected = [
            min(numbers.total(assignment) for assignment in _assignments(numbers) if assignment[feature] == choice)
            for choice, _ in enumerate(numbers.singles[feature])
        ]
        assert lowest.tolist() == pytest.approx(expected)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_move_changes_the_sum_as_the_total_says(shape: list[tuple[int, int]]) -> None:
    numbers = _random_sum(1, shape)
    selection = [len(values) - 1 for values in numbers.singles]
    for feature, values in enumerate(numbers.singles):
        moved = [[*selection[:feature], choice, *selection[feature + 1 :]] for choice, _ in enumerate(values)]
        expected = [numbers.total(assignment) - numbers.total(selection) for assignment in moved]
        assert numbers.moves(selection, feature).tolist() == pytest.approx(expected)


def test_the_scaled_the_priced_and_the_restricted_sum_follow_their_totals() -> None:
    numbers = _random_sum(3, SHAPES[3])
    costs = [np.arange(len(values), dtype=float) for values in numbers.singles]
    kept = [np.arange(len(values), dtype=np.intp)[::-1][:2] for values in numbers.singles]
    scaled, priced, restricted = numbers.scaled(-3.0, 0.5), numbers.with_costs(costs), numbers.restricted(kept)
    for assignment in _assignments(numbers):
        assert scaled.total(assignment) == pytest.approx(-3.0 * numbers.total(assignment) + 0.5)
        assert priced.total(assignment) == pytest.approx(numbers.total(assignment) + sum(assignment))
    for assignment in _assignments(restricted):
        chosen = [int(positions[choice]) for positions, choice in zip(kept, assignment, strict=True)]
        assert restricted.total(assignment) == pytest.approx(numbers.total(chosen))
    assert numbers.scaled(2.0).offset == pytest.approx(2.0 * numbers.offset)


def test_the_scale_is_the_largest_size_of_a_number_and_at_least_one() -> None:
    small = [np.array([0.5, -0.25])]
    term = PairNumbers(0, 1, np.array([[0.0, -8.0]]))
    assert PairSum(0.25, small, []).scale == pytest.approx(1.0)
    assert PairSum(-9.0, small, []).scale == pytest.approx(9.0)
    assert PairSum(0.0, [np.array([-7.0, 2.0])], []).scale == pytest.approx(7.0)
    assert PairSum(0.0, [np.array([1.0]), np.array([1.0, 1.0])], [term]).scale == pytest.approx(8.0)


@pytest.mark.parametrize(("shape", "largest"), [([], 5), ([(0, 1), (1, 2)], 20), ([(0, 1), (1, 2), (2, 0)], 60)])
def test_a_sum_fits_if_its_largest_table_does(
    monkeypatch: pytest.MonkeyPatch,
    shape: list[tuple[int, int]],
    largest: int,
) -> None:
    sizes = [3, 4, 5]
    singles = [np.zeros(size) for size in sizes]
    pairs = [PairNumbers(first, second, np.zeros((sizes[first], sizes[second]))) for first, second in shape]
    numbers = PairSum(0.0, singles, pairs)
    monkeypatch.setattr(pair_elimination, "LARGEST_TABLE", largest)
    assert numbers.fits()
    monkeypatch.setattr(pair_elimination, "LARGEST_TABLE", largest - 1)
    assert not numbers.fits()


def test_a_long_chain_needs_no_table_above_two_features() -> None:
    """The order starts at the ends of a star and of a chain, so many pair terms do not make the tables large."""
    size = 1000
    singles = [np.zeros(size) for _ in range(6)]
    table = np.zeros((size, size))
    chain = [PairNumbers(first, second, table) for first, second in itertools.pairwise(range(6))]
    star = [PairNumbers(0, second, table) for second in range(1, 6)]
    assert PairSum(0.0, singles, chain).fits()
    assert PairSum(0.0, singles, star).fits()
