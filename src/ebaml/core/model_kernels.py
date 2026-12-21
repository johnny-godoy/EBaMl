"""The compiled kernels of the linear model of a covering problem.

``ebaml.core.kernels`` holds the kernels of the searches. This module holds kernel K11, which computes the numbers of
the linear model that a MIP solver reads, and reads the picks of a solution. Each function passes the arrays of the
dtype that the Rust kernel reads, checks the hypotheses of its theorem, and returns Python values.
"""

import itertools
import math
from collections.abc import Iterable, Sequence

import numpy as np
import numpy.typing as npt

from ebaml.core import _kernels
from ebaml.core.exceptions import UnsupportedModelError

# The largest size of a quotient in the hypotheses `QuotientFits` of the theorems of kernel K11. It is also the largest
# size of `epsilon`, so that a need, `epsilon` minus a quotient, stays below the overflow threshold.
_LARGEST_QUOTIENT = 2.0**1000


def _quotient_fits(number: float, scale: float) -> bool:
    """Tell whether a number is finite and, divided by a finite positive scale, at most 2^1000 in size, exactly.

    The product of the scale and 2^1000 is exact, or it overflows to infinity when the exact product is above every
    finite number. So the comparison is the comparison of the exact real values.

    Returns
    -------
    bool
        True if the number is finite and its exact quotient by the scale is at most 2^1000 in size.

    """
    return math.isfinite(number) and abs(number) <= _LARGEST_QUOTIENT * scale


def _scales_fit(scales: Iterable[float]) -> bool:
    return all(math.isfinite(scale) and scale > 0 for scale in scales)


_RANGE_MESSAGE = (
    "The numbers of a covering problem and epsilon must be finite, each scale must be positive and finite, and each "
    "number divided by its scale, and epsilon, must be at most 2^1000 in size."
)


def scaled_rows(gains: npt.NDArray[np.floating], scales: Sequence[float], noise: float) -> list[list[float]]:
    """Run kernel K11: the coefficients of the linear model, one row for each margin.

    Each coefficient is a gain divided by the scale of its margin, or zero when the size of the quotient is below
    ``noise``. The theorem ``rust_scaled_rows_value`` of the paper of the local explanations proves that each
    coefficient is the quotient rounded once, or zero, and ``coefficient_error`` that it is within
    ``noise + u |g / s| + η / 2`` of the exact quotient.

    Parameters
    ----------
    gains: npt.NDArray[np.floating]
        The gains, one row for each choice and one column for each margin.
    scales: Sequence[float]
        The scale of each margin.
    noise: float
        The smallest size of a coefficient that the model keeps.

    Returns
    -------
    list[list[float]]
        For each margin, the coefficient of each choice.

    Raises
    ------
    UnsupportedModelError
        If a gain is not finite, a scale is not positive and finite, a gain divided by its scale is larger than
        2^1000 in size, or ``noise`` is not finite.

    Examples
    --------
    >>> scaled_rows(np.array([[1.0, -2.0], [1e-17, 4.0]]), [2.0, 4.0], 1e-12)
    [[0.5, 0.0], [-0.5, 1.0]]

    """
    gain_rows = np.asarray(gains, dtype=np.float64)
    # the kernel divides the gain at the flat position i by the scale i % len(scales)
    flat_gains = gain_rows.ravel().tolist()
    if not _scales_fit(scales) or not all(map(_quotient_fits, flat_gains, itertools.cycle(scales))):
        raise UnsupportedModelError(_RANGE_MESSAGE)
    if not math.isfinite(noise):
        msg = "The noise level of the linear model must be finite."
        raise UnsupportedModelError(msg)
    return _kernels.scaled_rows(gain_rows, list(scales), noise)


def scaled_needs(worst: Sequence[float], scales: Sequence[float], epsilon: float) -> list[float]:
    """Run kernel K11: the least value of each scaled margin, ``epsilon`` minus the worst case divided by the scale.

    The theorem ``rust_scaled_needs_value`` of the paper of the local explanations proves that each need is the exact
    difference of ``epsilon`` and the rounded quotient, rounded once.

    Parameters
    ----------
    worst: Sequence[float]
        The worst case of each margin.
    scales: Sequence[float]
        The scale of each margin.
    epsilon: float
        The least value of each scaled margin.

    Returns
    -------
    list[float]
        The need of each margin.

    Raises
    ------
    UnsupportedModelError
        If a worst case is not finite, a scale is not positive and finite, a worst case divided by its scale is larger
        than 2^1000 in size, or ``epsilon`` is not finite or larger than 2^1000 in size.

    Examples
    --------
    >>> scaled_needs([-2.0, 1.0], [4.0, 2.0], 0.25)
    [0.75, -0.25]

    """
    if (
        not _scales_fit(scales)
        # the kernel divides the worst case of each margin by the scale of the same margin
        or not all(map(_quotient_fits, worst, scales))
        or not _quotient_fits(epsilon, 1.0)
    ):
        raise UnsupportedModelError(_RANGE_MESSAGE)
    return _kernels.scaled_needs(list(worst), list(scales), epsilon)


def picked(values: Sequence[float], threshold: float) -> list[int]:
    """Run kernel K11: the positions of the values of a solution that are above ``threshold``, in order.

    The theorem ``rust_picked_eq`` of the paper of the local explanations proves that the kernel compares the real
    values.

    Parameters
    ----------
    values: Sequence[float]
        The value of each variable of a solution.
    threshold: float
        The value above which a variable counts as picked.

    Returns
    -------
    list[int]
        The positions of the picked variables.

    Raises
    ------
    UnsupportedModelError
        If a value or the threshold is not finite.

    Examples
    --------
    >>> picked([1.0, 0.0, 0.9999], 0.5)
    [0, 2]

    """
    if not all(math.isfinite(value) for value in [*values, threshold]):
        msg = "The values of a solution of the linear model must be finite."
        raise UnsupportedModelError(msg)
    return _kernels.picked(list(values), threshold)
