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
DIFFERENTIAL_CASE_COUNT = 100_000
DIFFERENTIAL_SEED = 1074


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
        (2.0**501, 1.0),
        (-(2.0**501), 2.0**501),
        (math.inf, 1.0),
        (math.nan, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
        (1.0, 2.0**501),
        (1.0, 2.0**-501),
    ],
)
def test_the_rows_reject_a_number_outside_the_range_of_the_theorems(gain: float, scale: float) -> None:
    with pytest.raises(UnsupportedModelError, match="at most 2\\^500"):
        model_kernels.scaled_rows(np.array([[gain]]), [scale], NOISE)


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
    [(2.0**501, 1.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 2.0**501), (1.0, 1.0, math.nan)],
)
def test_the_needs_reject_a_number_outside_the_range_of_the_theorems(
    worst: float,
    scale: float,
    epsilon: float,
) -> None:
    with pytest.raises(UnsupportedModelError, match="at most 2\\^500"):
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
