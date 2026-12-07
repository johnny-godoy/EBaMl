"""Tests of the binding of the compiled kernels."""

import math
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ebaml.core import kernels


def _starts_from_threads(rows: np.ndarray, call_count: int) -> list[list[int]]:
    """Run the kernel of the groups ``call_count`` times in a pool of threads.

    Returns
    -------
    list[list[int]]
        The starts of each call.

    """
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(kernels.group_starts, rows, 0.5) for _ in range(call_count)]
        return [future.result() for future in futures]


def test_the_kernel_of_the_groups_returns_the_first_bin_of_each_group() -> None:
    assert kernels.group_starts(np.array([[0.0], [0.1], [1.0], [1.05]]), 0.2) == [0, 2]


def test_the_kernel_of_the_groups_returns_no_group_for_no_bin() -> None:
    assert kernels.group_starts(np.empty((0, 1)), 0.2) == []


def test_the_kernel_reads_an_array_that_is_not_contiguous() -> None:
    rows = np.array([[0.0, 9.0], [0.1, 9.0], [1.0, 9.0]])[:, :1]
    assert kernels.group_starts(rows, 0.2) == [0, 2]


def test_the_kernel_reads_an_array_in_fortran_order() -> None:
    rows = np.asfortranarray([[0.0, 5.0], [0.1, 5.0], [3.0, 5.0]])
    assert kernels.group_starts(rows, 0.2) == [0, 2]


def test_the_kernel_of_the_groups_opens_a_group_at_a_nan_and_after_it() -> None:
    assert kernels.group_starts(np.array([[0.0], [np.nan], [0.0]]), 1.0) == [0, 1, 2]


def test_the_kernels_give_the_same_groups_from_many_threads() -> None:
    rows = np.random.default_rng(0).normal(size=(64, 3))
    expected = kernels.group_starts(rows, 0.5)
    assert _starts_from_threads(rows, 200) == [expected] * 200


def test_the_kernel_of_the_robust_scores_moves_each_score_by_z_deviations() -> None:
    scores = np.array([1.0, -1.0])
    deviations = np.array([0.5, 0.25])
    assert kernels.robust_scores(scores, deviations, 1, 2.0, towards_outcome=True).tolist() == [0.0, -1.5]
    assert kernels.robust_scores(scores, deviations, -1, 2.0, towards_outcome=False).tolist() == [0.0, 1.5]


def test_the_kernel_of_the_robust_scores_returns_no_score_for_no_bin() -> None:
    assert kernels.robust_scores(np.empty(0), np.empty(0), 1, 1.0, towards_outcome=True).tolist() == []


def test_the_kernel_of_the_robust_scores_reads_arrays_that_are_not_contiguous() -> None:
    pairs = np.array([[1.0, 0.5], [2.0, 0.25], [3.0, 1.0]])
    robust = kernels.robust_scores(pairs[:, 0], pairs[:, 1], 1, 1.0, towards_outcome=True)
    assert robust.tolist() == [0.5, 1.75, 2.0]


def test_the_kernel_of_the_robust_scores_rejects_arrays_of_two_lengths() -> None:
    with pytest.raises(ValueError, match="one deviation for each score"):
        kernels.robust_scores(np.zeros(2), np.zeros(3), 1, 1.0, towards_outcome=True)


def test_the_kernel_of_the_robust_scores_gives_the_same_scores_from_many_threads() -> None:
    random_generator = np.random.default_rng(0)
    scores, deviations = random_generator.normal(size=64), random_generator.exponential(size=64)
    expected = kernels.robust_scores(scores, deviations, -1, 1.5, towards_outcome=False)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(kernels.robust_scores, scores, deviations, -1, 1.5, towards_outcome=False) for _ in range(200)
        ]
        assert all(np.array_equal(future.result(), expected) for future in futures)


def _half_quantum(value: Fraction) -> Fraction:
    """Return half the unit in the last place of binary64 at a real value, as the bridge defines it.

    Returns
    -------
    Fraction
        ``2 ** (max(-1022, floor(log2 |value|)) - 53)``.

    """
    exponent = -1022 if value == 0 else max(-1022, math.frexp(abs(float(value)))[1] - 1)
    return Fraction(2) ** (exponent - 53)


_FINITE = st.floats(allow_nan=False, allow_infinity=False, min_value=-1e150, max_value=1e150)


@given(
    score=_FINITE,
    deviation=_FINITE.map(abs),
    z=st.floats(min_value=0.0, max_value=10.0),
    sign=st.sampled_from([1, -1]),
    towards_outcome=st.booleans(),
)
def test_each_robust_score_is_within_two_roundings_of_the_exact_score(
    score: float,
    deviation: float,
    z: float,
    sign: int,
    *,
    towards_outcome: bool,
) -> None:
    # robustScore_float_error: half a unit in the last place of the exact product, and of the rounded sum
    (robust,) = kernels.robust_scores(
        np.array([score]),
        np.array([deviation]),
        sign,
        z,
        towards_outcome=towards_outcome,
    )
    product = Fraction(z) * Fraction(deviation)
    signed = sign * Fraction(score)
    rounded_product = Fraction(z * deviation)
    combined = signed - rounded_product if towards_outcome else signed + rounded_product
    exact = signed - product if towards_outcome else signed + product
    assert abs(Fraction(float(robust)) - exact) <= _half_quantum(product) + _half_quantum(combined)
