"""Tests of the binding of the compiled kernels of a covering problem."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ebaml.core import cover_kernels
from ebaml.core.exceptions import UnprovenInputWarning, UnsupportedModelError


def test_the_check_of_a_cover_adds_the_gains_of_the_picked_rows_to_each_margin() -> None:
    check = cover_kernels.cover_check(np.array([-1.0, -2.0]), np.array([[2.0, 0.5], [0.25, 3.0]]), [1, 0])
    assert check == cover_kernels.CoverCheck([1.25, 1.5], sufficient=True, certified=True)


def test_the_check_of_a_cover_finds_a_margin_of_zero_insufficient_and_uncertified() -> None:
    check = cover_kernels.cover_check(np.array([-1.0]), np.array([[1.0]]), [0])
    assert (check.sufficient, check.certified) == (False, False)


def test_the_check_of_a_cover_does_not_certify_a_margin_inside_its_error_bound() -> None:
    check = cover_kernels.cover_check(np.array([-1.0]), np.array([[1.0 + 2.0**-52]]), [0])
    assert (check.sufficient, check.certified) == (True, False)


@pytest.mark.parametrize("bad", [math.inf, math.nan, 2.0**901])
def test_the_check_of_a_cover_rejects_a_gain_that_is_not_finite_or_too_large(bad: float) -> None:
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        cover_kernels.cover_check(np.array([-1.0]), np.array([[bad]]), [0])


def test_the_check_of_a_cover_rejects_a_worst_case_that_is_too_large() -> None:
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        cover_kernels.cover_check(np.array([2.0**901]), np.array([[1.0]]), [])


def test_the_kernel_of_the_check_of_a_cover_rejects_a_worst_case_for_each_of_two_column_counts() -> None:
    with pytest.raises(ValueError, match="1 worst cases and 2 columns"):
        cover_kernels.cover_check(np.array([-1.0]), np.array([[1.0, 2.0]]), [])


def test_the_kernel_of_the_check_of_a_cover_rejects_a_choice_that_is_not_a_row() -> None:
    with pytest.raises(ValueError, match="the choice 1 is not one of the 1 rows"):
        cover_kernels.cover_check(np.array([-1.0]), np.array([[1.0]]), [1])


_cover_numbers = st.floats(min_value=-4.0, max_value=4.0, allow_nan=False).map(lambda number: round(number, 1))


@st.composite
def _cover_inputs(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Draw the worst cases, the gains and the picked rows of a small covering problem.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, list[int]]
        The worst cases, the gains and the rows.

    """
    margin_count = draw(st.integers(min_value=1, max_value=3))
    row_count = draw(st.integers(min_value=1, max_value=4))
    worst = np.array(draw(st.lists(_cover_numbers, min_size=margin_count, max_size=margin_count)))
    gains = np.array(
        draw(st.lists(_cover_numbers, min_size=margin_count * row_count, max_size=margin_count * row_count)),
    ).reshape(row_count, margin_count)
    rows = draw(st.lists(st.integers(min_value=0, max_value=row_count - 1), max_size=4))
    return worst, gains, rows


@given(inputs=_cover_inputs())
def test_the_check_of_a_cover_sums_in_order_and_a_certified_check_has_the_sign_of_the_exact_sum(
    inputs: tuple[np.ndarray, np.ndarray, list[int]],
) -> None:
    worst, gains, rows = inputs
    check = cover_kernels.cover_check(worst, gains, rows)
    totals = []
    exact_totals = []
    for margin, margin_worst in enumerate(worst.tolist()):
        total = margin_worst
        exact = Fraction(margin_worst)
        for row in rows:
            total += float(gains[row, margin])
            exact += Fraction(float(gains[row, margin]))
        totals.append(total)
        exact_totals.append(exact)
    assert check.margins == totals
    if check.certified:
        assert check.sufficient == all(exact > 0 for exact in exact_totals)


def test_the_removal_pass_removes_the_rows_that_the_set_does_not_need_from_the_last() -> None:
    gains = np.array([[2.0, 0.0], [0.0, 2.0], [1.5, 1.5]])
    assert cover_kernels.prune_cover(np.array([-1.0, -1.0]), gains, [2, 0, 1]) == [2]


def test_the_removal_pass_keeps_a_set_that_is_not_sufficient() -> None:
    assert cover_kernels.prune_cover(np.array([-1.0]), np.array([[0.5], [0.25]]), [1, 0]) == [1, 0]


def test_the_removal_pass_rejects_a_gain_that_is_not_finite() -> None:
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        cover_kernels.prune_cover(np.array([-1.0]), np.array([[math.nan]]), [0])


def test_the_kernel_of_the_removal_pass_rejects_a_choice_that_is_not_a_row() -> None:
    with pytest.raises(ValueError, match="the choice 2 is not one of the 1 rows"):
        cover_kernels.prune_cover(np.array([-1.0]), np.array([[1.0]]), [2])


@st.composite
def _nonnegative_cover_inputs(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Draw a covering problem with gains at least zero, and a list of distinct rows.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, list[int]]
        The worst cases, the gains and the rows.

    """
    worst, gains, _ = draw(_cover_inputs())
    rows = draw(st.permutations(list(range(gains.shape[0]))))
    return worst, np.abs(gains), rows


@given(inputs=_nonnegative_cover_inputs())
def test_the_removal_pass_returns_a_sufficient_sublist_from_which_no_row_can_be_removed(
    inputs: tuple[np.ndarray, np.ndarray, list[int]],
) -> None:
    worst, gains, rows = inputs
    kept = cover_kernels.prune_cover(worst, gains, rows)
    assert kept == [row for row in rows if row in kept]
    if cover_kernels.cover_check(worst, gains, rows).sufficient:
        assert cover_kernels.cover_check(worst, gains, kept).sufficient
        for row in kept:
            assert not cover_kernels.cover_check(worst, gains, [other for other in kept if other != row]).sufficient


def test_the_reduction_removes_the_rows_with_no_positive_gain_and_the_dominated_rows() -> None:
    gains = np.array([[2.0], [1.0], [2.0], [0.0], [-1.0]])
    assert cover_kernels.reduce_cover(gains, [0, 3, 4, 5]) == [0]


def test_the_reduction_keeps_rows_that_no_row_of_their_own_group_dominates() -> None:
    gains = np.array([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]])
    assert cover_kernels.reduce_cover(gains, [0, 2, 3]) == [0, 1, 2]


def test_the_reduction_rejects_a_gain_that_is_not_finite() -> None:
    with pytest.raises(UnsupportedModelError, match="must be finite"):
        cover_kernels.reduce_cover(np.array([[math.inf]]), [0, 1])


@pytest.mark.parametrize("bounds", [[0, 2, 1], [0, 3]])
def test_the_kernel_of_the_reduction_rejects_bounds_that_decrease_or_pass_the_rows(bounds: list[int]) -> None:
    with pytest.raises(ValueError, match="bounds of the groups that do not decrease"):
        cover_kernels.reduce_cover(np.array([[1.0], [2.0]]), bounds)


def _exactly_kept(gains: np.ndarray, start: int, stop: int, row: int) -> bool:
    """Apply the rules of Corollary 5 to the exact values of the gains.

    Returns
    -------
    bool
        Whether the row is useful and no useful row of its group dominates it.

    """
    exact = [[Fraction(gain) for gain in gains_of_row] for gains_of_row in gains.tolist()]

    def useful(candidate: int) -> bool:
        return any(gain > 0 for gain in exact[candidate])

    def dominates(stronger: int, weaker: int) -> bool:
        pairs = list(zip(exact[stronger], exact[weaker], strict=True))
        at_least = all(strong >= weak for strong, weak in pairs)
        return at_least and (stronger < weaker or any(strong > weak for strong, weak in pairs))

    return useful(row) and not any(useful(other) and dominates(other, row) for other in range(start, stop))


@given(
    inputs=_cover_inputs(),
    sizes=st.lists(st.integers(min_value=0, max_value=3), min_size=1, max_size=4),
)
def test_the_reduction_returns_the_rows_that_the_rules_of_corollary_5_keep(
    inputs: tuple[np.ndarray, np.ndarray, list[int]],
    sizes: list[int],
) -> None:
    _, gains, _ = inputs
    bounds = [0]
    for size in sizes:
        bounds.append(min(bounds[-1] + size, gains.shape[0]))
    expected = [
        row
        for start, stop in itertools.pairwise(bounds)
        for row in range(start, stop)
        if _exactly_kept(gains, start, stop, row)
    ]
    assert cover_kernels.reduce_cover(gains, bounds) == expected


@pytest.mark.parametrize(
    ("size", "by_size", "proved", "certified", "code"),
    [(2, True, True, False, 3), (2, True, False, True, 0), (2, False, True, True, 1), (3, True, False, True, 2)],
)
def test_the_status_of_a_cover_puts_a_missing_certificate_first(
    size: int,
    *,
    by_size: bool,
    proved: bool,
    certified: bool,
    code: int,
) -> None:
    assert cover_kernels.cover_status(size, 2, by_size=by_size, proved=proved, certified=certified) == code


@pytest.mark.usefixtures("warn_unproven")
def test_the_check_of_a_cover_runs_on_a_gain_outside_the_proved_range() -> None:
    with pytest.warns(UnprovenInputWarning, match="covering problem"):
        check = cover_kernels.cover_check(np.array([-1.0]), np.array([[2.0**901]]), [0])
    assert check.in_proved_range is False


@pytest.mark.usefixtures("warn_unproven")
def test_the_check_of_a_cover_runs_on_a_worst_case_outside_the_proved_range() -> None:
    with pytest.warns(UnprovenInputWarning, match="covering problem"):
        check = cover_kernels.cover_check(np.array([-(2.0**901)]), np.array([[1.0]]), [0])
    assert check.in_proved_range is False


@pytest.mark.usefixtures("warn_unproven")
def test_the_check_of_a_cover_inside_the_range_keeps_its_certificate_and_warns_of_nothing(
    recwarn: pytest.WarningsRecorder,
) -> None:
    check = cover_kernels.cover_check(np.array([-1.0, -2.0]), np.array([[2.0, 0.5], [0.25, 3.0]]), [1, 0])
    assert check == cover_kernels.CoverCheck([1.25, 1.5], sufficient=True, certified=True)
    assert len(recwarn) == 0


@pytest.mark.usefixtures("warn_unproven")
@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_the_warn_mode_still_rejects_a_cover_number_that_is_not_finite(bad: float) -> None:
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        cover_kernels.cover_check(np.array([-1.0]), np.array([[bad]]), [0])
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        cover_kernels.cover_check(np.array([bad]), np.array([[1.0]]), [0])


@pytest.mark.usefixtures("warn_unproven")
def test_the_removal_pass_of_a_cover_runs_on_a_gain_outside_the_proved_range_as_the_check_does() -> None:
    # the greedy ends with the removal pass, so a pass that rejects what the check allows makes the warn mode useless
    with pytest.warns(UnprovenInputWarning, match="covering problem"):
        kept = cover_kernels.prune_cover(np.array([-1.0]), np.array([[2.0**901], [1.0]]), [0, 1])
    assert kept == [0]
