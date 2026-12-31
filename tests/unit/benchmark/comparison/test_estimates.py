"""Tests of the means, the shares and the differences with their intervals."""

import pytest
from benchmark.comparison.estimates import Estimate, estimate, paired_difference, share


def test_no_values_give_no_estimate() -> None:
    assert estimate([]) is None
    assert share([]) is None


def test_the_interval_of_an_estimate_holds_its_mean() -> None:
    found = estimate([0, 1, 1, 0, 1])
    assert found is not None
    assert found.mean == pytest.approx(0.6)
    assert found.low < 0.6 < found.high
    assert found.count == 5


def test_equal_values_have_an_interval_of_no_width() -> None:
    assert estimate([2.0, 2.0]) == Estimate(2.0, 2.0, 2.0, 2)


@pytest.mark.parametrize(("success", "low", "high"), [(True, 0.7354, 1.0), (False, 0.0, 0.2646)])
def test_twelve_equal_tries_leave_doubt_about_a_share(*, success: bool, low: float, high: float) -> None:
    """The bootstrap gave 12 of 12 the interval from 100 % to 100 %. The bound of the exact one is 0.025 ** (1 / 12)."""
    found = share([success] * 12)
    assert found is not None
    assert (found.low, found.high, found.count) == (pytest.approx(low, abs=1e-4), pytest.approx(high, abs=1e-4), 12)


def test_a_difference_has_the_interval_of_the_paired_t_test() -> None:
    # differences 1, 2, 3: mean 2, standard error 1 / sqrt(3), and 4.3027 is the quantile of t with 2 degrees of freedom
    found = paired_difference([2, 4, 6], [1, 2, 3])
    assert found is not None
    assert (found.mean, found.low, found.high) == pytest.approx((2.0, 2 - 2.48414, 2 + 2.48414), abs=1e-4)


def test_one_pair_shows_no_spread() -> None:
    assert paired_difference([1.0], [0.0]) is None


def test_methods_with_other_cases_cannot_be_paired() -> None:
    with pytest.raises(ValueError, match="shorter"):
        paired_difference([1.0, 0.0], [1.0])
