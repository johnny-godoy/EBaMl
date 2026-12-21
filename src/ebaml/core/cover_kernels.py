"""The compiled kernels of a covering problem.

The kernels are the check of a set (K7), the removal pass (K8), the reduction (K9) and the status of a set (K10).

``ebaml.core.kernels`` holds the kernels of the threshold search. This module holds the kernels that the covering
problem of ``ebaml.local.covering_problem`` calls, in the same form: one function for each kernel, which passes NumPy
arrays of the dtype that the kernel reads and returns Python values.
"""

import math
from collections.abc import Sequence

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.core import _kernels
from ebaml.core.exceptions import UnsupportedModelError
from ebaml.core.proved_range import numbers_in_proved_range


def _check_cover_numbers(
    worst: npt.NDArray[np.float64],
    gains: npt.NDArray[np.float64],
    *,
    reports_range: bool,
) -> bool:
    """Check the size of the numbers that the theorems of kernels K7 and K8 assume.

    Parameters
    ----------
    worst: npt.NDArray[np.float64]
        The worst case of each margin.
    gains: npt.NDArray[np.float64]
        The gains.
    reports_range: bool
        Whether the result reports a number outside the proved range (``_check_features``).

    Returns
    -------
    bool
        ``True`` if every number is inside the proved range, and ``False`` if the setting allows a number outside it.
        A worst case or a gain that is not finite, or that the setting does not allow, raises ``UnsupportedModelError``.

    """
    msg = "The worst cases and the gains of a covering problem must be finite and at most 2^900 in size."
    proved_worst = numbers_in_proved_range(worst, msg, reports_range=reports_range)
    proved_gains = numbers_in_proved_range(gains, msg, reports_range=reports_range)
    return proved_worst and proved_gains


# The tolerance of the certificate of kernel K7 covers k + 2 error units of the run (k picks). The factors are
# 4 u (k + 2) and 2 eta (k + 2) of the theorem `rust_cover_check_certified`.
_COVER_SLACK_EXPONENT = -51
_COVER_FLOOR_EXPONENT = -1073


@attrs.frozen
class CoverCheck:
    """The answer of kernel K7 for a set of picks of a covering problem.

    ``margins`` holds the worst case of each margin plus the gains of the picks, added in the order of the picks.
    ``sufficient`` says that every margin is above zero. ``certified`` says that every margin is farther from zero than
    the error bound of the run, so that ``sufficient`` is the answer of the exact arithmetic. ``in_proved_range`` says
    that every worst case and gain is at most ``2^900`` in size, so that the theorem covers the run. It is false only
    with ``EBAML_UNPROVEN_INPUTS=warn``. The check is proved only if both flags are true.
    """

    margins: list[float]
    sufficient: bool
    certified: bool
    in_proved_range: bool = True


def cover_check(
    worst: npt.NDArray[np.floating],
    gains: npt.NDArray[np.floating],
    rows: Sequence[int],
) -> CoverCheck:
    """Run kernel K7: the margins of a set of picks of a covering problem, and the check that each one is above zero.

    The theorem ``rust_cover_check_certified`` of the paper of the local explanations proves that a certified check
    gives the sign of the exact sum of each margin: the check is sufficient exactly when each exact sum is above zero.
    ``_check_cover_numbers`` raises ``UnsupportedModelError`` for a worst case or a gain that is not finite or is
    larger than 2^900 in size.

    Parameters
    ----------
    worst: npt.NDArray[np.floating]
        The worst case of each margin.
    gains: npt.NDArray[np.floating]
        The gains, one row for each alternative and one column for each margin.
    rows: Sequence[int]
        The rows of the picked alternatives, in the order of the sum.

    Returns
    -------
    CoverCheck
        The margins, the check, the flag of the certificate and the flag of the proved range.

    Examples
    --------
    >>> check = cover_check(np.array([-1.0, -1.0]), np.array([[2.0, 0.0], [1.5, 1.5]]), [1])
    >>> check.margins, check.sufficient, check.certified
    ([0.5, 0.5], True, True)

    """
    worst_values = np.asarray(worst, dtype=np.float64)
    gain_rows = np.asarray(gains, dtype=np.float64)
    proved = _check_cover_numbers(worst_values, gain_rows, reports_range=True)
    unit_count = len(rows) + 2
    margins, sufficient, certified, _ = _kernels.cover_check(
        worst_values,
        gain_rows,
        list(rows),
        math.ldexp(unit_count, _COVER_SLACK_EXPONENT),
        math.ldexp(unit_count, _COVER_FLOOR_EXPONENT),
    )
    return CoverCheck(margins.tolist(), sufficient, certified, in_proved_range=proved)


def prune_cover(
    worst: npt.NDArray[np.floating],
    gains: npt.NDArray[np.floating],
    rows: Sequence[int],
) -> list[int]:
    """Run kernel K8: the removal pass of the greedy of a covering problem.

    From the last row of ``rows`` to the first, the kernel removes each row whose removal keeps the set sufficient for
    the check of kernel K7. The theorem ``rust_prune_cover_minimal`` of the paper of the local explanations proves
    that the result is a sufficient sublist of a sufficient set, and that no row of it can be removed when every gain
    of the rows is at least zero. The inputs have the limits of ``cover_check``. With ``EBAML_UNPROVEN_INPUTS=warn``,
    the kernel also runs on a number outside the proved range, as ``cover_check`` does. No theorem then covers the
    kept rows, and the check of the kept rows with ``cover_check`` reports that they are not in the proved range.

    Parameters
    ----------
    worst: npt.NDArray[np.floating]
        The worst cases, as in ``cover_check``.
    gains: npt.NDArray[np.floating]
        The gains, as in ``cover_check``.
    rows: Sequence[int]
        The rows of the picked alternatives, in the order of the picks.

    Returns
    -------
    list[int]
        The kept rows, in the order of ``rows``.

    Examples
    --------
    >>> prune_cover(np.array([-1.0, -1.0]), np.array([[2.0, 0.0], [0.0, 2.0], [1.5, 1.5]]), [0, 1, 2])
    [0, 1]

    """
    worst_values = np.asarray(worst, dtype=np.float64)
    gain_rows = np.asarray(gains, dtype=np.float64)
    _check_cover_numbers(worst_values, gain_rows, reports_range=True)
    return _kernels.prune_cover(worst_values, gain_rows, list(rows))


def reduce_cover(gains: npt.NDArray[np.floating], bounds: Sequence[int]) -> list[int]:
    """Run kernel K9: the reduction of a covering problem.

    The group ``group`` holds the rows from ``bounds[group]`` to ``bounds[group + 1]``. The kernel keeps each row with
    a gain above zero for some margin, unless another such row of its group has a gain at least as large for every
    margin, and a larger gain for some margin or a lower row. The theorem ``rust_reduce_cover_kept`` of the paper of
    the local explanations proves that the kernel returns the alternatives that Corollary 5 keeps.

    Parameters
    ----------
    gains: npt.NDArray[np.floating]
        The gains, one row for each alternative and one column for each margin.
    bounds: Sequence[int]
        The first row of each group, then the number of rows.

    Returns
    -------
    list[int]
        The kept rows, in order.

    Raises
    ------
    UnsupportedModelError
        If a gain is not finite.

    Examples
    --------
    >>> reduce_cover(np.array([[2.0], [1.0], [2.0], [0.0], [-1.0]]), [0, 3, 4, 5])
    [0]

    """
    gain_rows = np.asarray(gains, dtype=np.float64)
    if not np.all(np.isfinite(gain_rows)):
        msg = "The gains of a covering problem must be finite."
        raise UnsupportedModelError(msg)
    return _kernels.reduce_cover(gain_rows, list(bounds))


def cover_status(size: int, lower_bound: int, *, by_size: bool, proved: bool, certified: bool) -> int:
    """Run kernel K10: the status of the set that a search of a covering problem returns.

    The theorem ``smallest_of_status`` of the paper of the local explanations proves that the code ``0`` gives the
    fewest changes when every sufficient set has at least ``lower_bound`` picks.

    Parameters
    ----------
    size: int
        The number of picks of the set.
    lower_bound: int
        The number of picks that every sufficient set needs.
    by_size: bool
        True for a search of the smallest set, False for a search of the cheapest set.
    proved: bool
        True if the solver proved the set.
    certified: bool
        True if kernel K7 certified the check of the set.

    Returns
    -------
    int
        ``0`` at the lower bound, ``1`` proved by the solver, ``2`` with no proof, ``3`` if the check is not certified.

    Examples
    --------
    >>> cover_status(2, 2, by_size=True, proved=False, certified=True)
    0

    """
    return _kernels.cover_status(size, lower_bound, by_size=by_size, proved=proved, certified=certified)
