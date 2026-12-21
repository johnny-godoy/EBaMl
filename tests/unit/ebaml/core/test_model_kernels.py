"""Tests of the kernels of the linear model."""

import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ebaml.core import model_kernels
from ebaml.core.exceptions import UnsupportedModelError

NOISE = 1e-12
UNIT_ROUNDOFF = Fraction(1, 2**53)
SMALLEST_SUBNORMAL = Fraction(1, 2**1074)

# the scales and the numbers in the range of the theorems of kernel K11: a scale from 2^-500 to 2^500, and a number of
# at most 2^500 in size, subnormal numbers included
sizes: st.SearchStrategy[float] = st.floats(min_value=2.0**-500, max_value=2.0**500)
numbers: st.SearchStrategy[float] = st.floats(min_value=-(2.0**500), max_value=2.0**500)

SMALLEST_SUBNORMAL_FLOAT = 2.0**-1074
LARGEST_QUOTIENT = 2**1000
LARGEST_FLOAT = 2.0**1023 * (2 - 2.0**-52)
DIFFERENTIAL_CASE_COUNT = 100_000
DIFFERENTIAL_SEED = 1074


def fits_the_theorems(number: float, scale: float) -> bool:
    """Tell whether a number and a scale meet the hypotheses of the theorems of kernel K11, by exact arithmetic.

    Returns
    -------
    bool
        True if both are finite, the scale is positive, and the exact quotient is at most 2^1000 in size.

    """
    if not (math.isfinite(number) and math.isfinite(scale) and scale > 0):
        return False
    return abs(Fraction(number)) <= LARGEST_QUOTIENT * Fraction(scale)


@st.composite
def pairs_near_the_limit(draw: st.DrawFn) -> tuple[float, float]:
    """Draw a scale and a number one or a few steps away from 2^1000 times the scale.

    Returns
    -------
    tuple[float, float]
        The number and the scale.

    """
    scale = draw(st.floats(min_value=SMALLEST_SUBNORMAL_FLOAT, max_value=2.0**30))
    number = min(scale * float(LARGEST_QUOTIENT), LARGEST_FLOAT)
    for _ in range(draw(st.integers(0, 3))):
        number = math.nextafter(number, draw(st.sampled_from([0.0, math.inf])))
    return draw(st.sampled_from([number, -number])), scale


# any pair of floats, infinities and NaN included, and pairs near the limit of the quotient
any_pairs: st.SearchStrategy[tuple[float, float]] = st.one_of(
    st.tuples(st.floats(), st.floats()),
    pairs_near_the_limit(),
)


def round_to_binary64(exact: Fraction) -> Fraction:
    """Round an exact number to the nearest binary64 number, ties to even, as ``roundFinite`` of the proofs does.

    Returns
    -------
    Fraction
        The binary64 number nearest to ``exact``, with the quantum ``2^-1074`` below the smallest normal number.

    """
    if exact == 0:
        return Fraction(0)
    size = abs(exact)
    exponent = size.numerator.bit_length() - size.denominator.bit_length()
    if Fraction(2) ** exponent > size:
        exponent -= 1
    quantum = Fraction(2) ** (max(exponent, -1022) - 52)
    scaled = exact / quantum
    floor = math.floor(scaled)
    remainder = scaled - floor
    rounds_up = remainder > Fraction(1, 2) or (remainder == Fraction(1, 2) and floor % 2 == 1)
    return (floor + rounds_up) * quantum


def test_the_rows_divide_each_gain_by_the_scale_of_its_margin_and_drop_the_noise() -> None:
    gains = np.array([[1.0, -2.0], [1e-17, 4.0], [3.0, 0.0]])
    assert model_kernels.scaled_rows(gains, [2.0, 4.0], NOISE) == [[0.5, 0.0, 1.5], [-0.5, 1.0, 0.0]]


def test_the_rows_of_a_problem_with_no_choice_are_empty() -> None:
    assert model_kernels.scaled_rows(np.empty((0, 2)), [1.0, 1.0], NOISE) == [[], []]


def test_the_rows_of_a_problem_with_no_margin_are_empty() -> None:
    assert model_kernels.scaled_rows(np.empty((3, 0)), [], NOISE) == []


def test_the_rows_keep_a_quotient_of_the_size_of_the_noise() -> None:
    assert model_kernels.scaled_rows(np.array([[1e-12], [-1e-12]]), [1.0], NOISE) == [[1e-12, -1e-12]]


@pytest.mark.parametrize(
    ("gain", "scale"),
    [
        (math.inf, 1.0),
        (math.nan, 1.0),
        (math.inf, math.inf),
        (1.0, 0.0),
        (1.0, -1.0),
        (1.0, math.inf),
        (1.0, math.nan),
        (1.0, 2.0**-1001),
        (2.0**-73, SMALLEST_SUBNORMAL_FLOAT),
    ],
)
def test_the_rows_reject_a_number_outside_the_range_of_the_theorems(gain: float, scale: float) -> None:
    with pytest.raises(UnsupportedModelError, match="at most 2\\^1000"):
        model_kernels.scaled_rows(np.array([[gain]]), [scale], NOISE)


@pytest.mark.parametrize(
    ("gain", "scale", "coefficient"),
    [
        (1.0, 2.0**-1000, 2.0**1000),
        (1e300, 1e300, 1.0),
        (LARGEST_FLOAT, LARGEST_FLOAT, 1.0),
        (SMALLEST_SUBNORMAL_FLOAT, SMALLEST_SUBNORMAL_FLOAT, 1.0),
        (-(2.0**-1060), 2.0**-1062, -4.0),
    ],
)
def test_the_rows_accept_numbers_and_scales_of_any_size_whose_quotient_fits(
    gain: float,
    scale: float,
    coefficient: float,
) -> None:
    assert model_kernels.scaled_rows(np.array([[gain]]), [scale], NOISE) == [[coefficient]]


@given(pair=any_pairs)
def test_the_rows_accept_a_gain_and_a_scale_exactly_when_they_meet_the_hypotheses(pair: tuple[float, float]) -> None:
    gain, scale = pair
    if fits_the_theorems(gain, scale):
        model_kernels.scaled_rows(np.array([[gain]]), [scale], NOISE)
    else:
        with pytest.raises(UnsupportedModelError):
            model_kernels.scaled_rows(np.array([[gain]]), [scale], NOISE)


def test_the_rows_pair_each_gain_with_the_scale_of_its_margin() -> None:
    with pytest.raises(UnsupportedModelError):
        model_kernels.scaled_rows(np.array([[1.0, 1.0], [1.0, 1.0]]), [1.0, 2.0**-1001], NOISE)


@pytest.mark.parametrize("noise", [math.nan, math.inf])
def test_the_rows_reject_a_noise_level_that_is_not_finite(noise: float) -> None:
    with pytest.raises(UnsupportedModelError, match="noise"):
        model_kernels.scaled_rows(np.array([[1.0]]), [1.0], noise)


@pytest.mark.parametrize(
    ("gain", "scale", "coefficient"),
    [
        (SMALLEST_SUBNORMAL_FLOAT, 3.0, 0.0),
        (SMALLEST_SUBNORMAL_FLOAT, 2.0, 0.0),
        (SMALLEST_SUBNORMAL_FLOAT, 1.5, SMALLEST_SUBNORMAL_FLOAT),
        (-SMALLEST_SUBNORMAL_FLOAT, 1.5, -SMALLEST_SUBNORMAL_FLOAT),
        (2.0**-600, 2.0**499, 0.0),
        (2.0**-600, 2.0**400, 2.0**-1000),
    ],
)
def test_a_quotient_below_the_smallest_subnormal_number_rounds_to_zero_or_to_that_number(
    gain: float,
    scale: float,
    coefficient: float,
) -> None:
    assert model_kernels.scaled_rows(np.array([[gain]]), [scale], 0.0) == [[coefficient]]


def test_each_coefficient_agrees_with_an_exact_oracle_of_the_rounding_near_the_subnormal_numbers() -> None:
    random_generator = np.random.default_rng(DIFFERENTIAL_SEED)
    # most quotients near the smallest subnormal number, and each scale exponent so that the gain is a binary64 number
    tiny_quotient = random_generator.random(DIFFERENTIAL_CASE_COUNT) < 0.8
    quotient_exponents = np.where(
        tiny_quotient,
        random_generator.integers(-1080, -1070, DIFFERENTIAL_CASE_COUNT, endpoint=True),
        random_generator.integers(-1070, 500, DIFFERENTIAL_CASE_COUNT),
    )
    scale_exponents = random_generator.integers(
        np.maximum(-500, -1074 - quotient_exponents),
        np.minimum(499, 499 - quotient_exponents),
        endpoint=True,
    )
    gain_exponents = quotient_exponents + scale_exponents
    signs = random_generator.choice([-1.0, 1.0], DIFFERENTIAL_CASE_COUNT)
    gains = signs * np.ldexp(random_generator.uniform(1.0, 2.0, DIFFERENTIAL_CASE_COUNT), gain_exponents)
    scales = np.ldexp(random_generator.uniform(1.0, 2.0, DIFFERENTIAL_CASE_COUNT), scale_exponents).tolist()
    rows = model_kernels.scaled_rows(gains.reshape(1, -1), scales, 0.0)
    expected = [
        [float(round_to_binary64(Fraction(gain) / Fraction(scale)))]
        for gain, scale in zip(gains.tolist(), scales, strict=True)
    ]
    assert rows == expected


@given(gain=numbers, scale=sizes)
def test_each_coefficient_is_the_quotient_rounded_once_or_zero_below_the_noise(gain: float, scale: float) -> None:
    (row,) = model_kernels.scaled_rows(np.array([[gain]]), [scale], NOISE)
    rounded = gain / scale
    assert row == [rounded if abs(rounded) >= NOISE else 0.0]


@given(gain=numbers, scale=sizes)
def test_each_coefficient_is_within_the_bound_of_its_theorem(gain: float, scale: float) -> None:
    ((coefficient,),) = model_kernels.scaled_rows(np.array([[gain]]), [scale], NOISE)
    exact = Fraction(gain) / Fraction(scale)
    bound = Fraction(NOISE) + UNIT_ROUNDOFF * abs(exact) + SMALLEST_SUBNORMAL / 2
    assert abs(Fraction(coefficient) - exact) <= bound


def test_the_needs_subtract_the_scaled_worst_case_from_epsilon() -> None:
    assert model_kernels.scaled_needs([-2.0, 1.0, 0.0], [4.0, 2.0, 1.0], 0.25) == [0.75, -0.25, 0.25]


@pytest.mark.parametrize(
    ("worst", "scale", "epsilon"),
    [
        (math.inf, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 2.0**-1001, 0.0),
        (1.0, 1.0, 2.0**1001),
        (1.0, 1.0, math.nan),
        (1.0, 1.0, -math.inf),
    ],
)
def test_the_needs_reject_a_number_outside_the_range_of_the_theorems(
    worst: float,
    scale: float,
    epsilon: float,
) -> None:
    with pytest.raises(UnsupportedModelError, match="at most 2\\^1000"):
        model_kernels.scaled_needs([worst], [scale], epsilon)


def test_the_needs_accept_numbers_of_any_size_whose_quotient_fits() -> None:
    assert model_kernels.scaled_needs([1e300, -(2.0**-1074)], [1e300, 2.0**-1074], 2.0**1000) == [
        2.0**1000 - 1.0,
        2.0**1000 + 1.0,
    ]


@given(pair=any_pairs, epsilon=st.one_of(st.floats(), pairs_near_the_limit().map(lambda pair: pair[0] / pair[1])))
def test_the_needs_accept_a_worst_case_a_scale_and_epsilon_exactly_when_they_meet_the_hypotheses(
    pair: tuple[float, float],
    epsilon: float,
) -> None:
    worst, scale = pair
    if fits_the_theorems(worst, scale) and fits_the_theorems(epsilon, 1.0):
        model_kernels.scaled_needs([worst], [scale], epsilon)
    else:
        with pytest.raises(UnsupportedModelError):
            model_kernels.scaled_needs([worst], [scale], epsilon)


@given(worst=numbers, scale=sizes, epsilon=numbers)
def test_each_need_is_epsilon_minus_the_rounded_quotient_rounded_once(
    worst: float,
    scale: float,
    epsilon: float,
) -> None:
    assert model_kernels.scaled_needs([worst], [scale], epsilon) == [epsilon - worst / scale]


def test_the_picks_are_the_positions_of_the_values_above_the_threshold() -> None:
    assert model_kernels.picked([1.0, 0.0, 0.5, 0.9999, 0.5000001], 0.5) == [0, 3, 4]


@pytest.mark.parametrize("values", [[math.nan], [0.0, math.inf]])
def test_the_picks_reject_a_value_that_is_not_finite(values: list[float]) -> None:
    with pytest.raises(UnsupportedModelError, match="finite"):
        model_kernels.picked(values, 0.5)


def test_the_picks_reject_a_threshold_that_is_not_finite() -> None:
    with pytest.raises(UnsupportedModelError, match="finite"):
        model_kernels.picked([1.0], math.nan)


@given(values=st.lists(st.floats(allow_nan=False, allow_infinity=False)), threshold=st.floats(-2, 2))
def test_the_picks_compare_each_value_with_the_threshold(values: list[float], threshold: float) -> None:
    expected = [position for position, value in enumerate(values) if value > threshold]
    assert model_kernels.picked(values, threshold) == expected
