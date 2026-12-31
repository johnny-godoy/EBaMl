"""The means, the shares and the differences of the comparison, each with an interval of ``CONFIDENCE``.

Choose the function by what one value is. A count of successes needs ``share``, because a bootstrap of 12 successes in
12 tries gives an interval of no width, and that claims a certainty that 12 tries cannot give. Two methods on the same
cases need ``paired_difference``, because two intervals that overlap say nothing about their difference.
"""

import math
from collections.abc import Sequence

import attrs
import numpy as np
import numpy.typing as npt
from scipy import stats

from benchmark.comparison.tables import SEED

RESAMPLES = 2000
CONFIDENCE = 0.95


@attrs.frozen
class Estimate:
    """A mean, a share or a difference over people, graphs or tasks, with its interval."""

    mean: float
    low: float
    high: float
    count: int


def estimate(values: Sequence[float]) -> Estimate | None:
    """Compute a mean and its percentile bootstrap interval.

    Parameters
    ----------
    values: Sequence[float]
        One value for each independent person, graph or task. Average the repeats of one graph first.

    Returns
    -------
    Estimate | None
        The mean with the interval of ``CONFIDENCE``, or ``None`` without values.

    """
    if not values:
        return None
    sample: npt.NDArray[np.float64] = np.asarray(values, dtype=float)
    positions = np.random.default_rng(SEED).integers(0, len(sample), (RESAMPLES, len(sample)))
    tail = (1 - CONFIDENCE) / 2
    low, high = np.quantile(sample[positions].mean(axis=1), [tail, 1 - tail]).tolist()
    return Estimate(float(sample.mean()), low, high, len(sample))


def share(successes: Sequence[bool]) -> Estimate | None:
    """Compute a share of successes and its exact interval (Clopper and Pearson).

    Parameters
    ----------
    successes: Sequence[bool]
        Whether each person or question is a success.

    Returns
    -------
    Estimate | None
        The share with the interval of ``CONFIDENCE``, or ``None`` without values.

    """
    if not successes:
        return None
    count, right = len(successes), sum(successes)
    interval = stats.binomtest(right, count).proportion_ci(CONFIDENCE, method="exact")
    return Estimate(right / count, float(interval.low), float(interval.high), count)


def paired_difference(first: Sequence[float], second: Sequence[float]) -> Estimate | None:
    """Compute the mean difference of two methods on the same cases, with the interval of the paired t-test.

    Parameters
    ----------
    first: Sequence[float]
        The score of the first method for each case.
    second: Sequence[float]
        The score of the second method for the same cases, in the same order.

    Returns
    -------
    Estimate | None
        The first minus the second, or ``None`` with fewer than two cases, which show no spread.

    """
    differences: npt.NDArray[np.float64] = np.asarray(
        [one - other for one, other in zip(first, second, strict=True)],
        dtype=float,
    )
    count = len(differences)
    if count < 2:  # ruff: ignore[magic-value-comparison] -- a spread needs two values, and a name would say no more
        return None
    mean = float(differences.mean())
    margin = float(stats.t.ppf((1 + CONFIDENCE) / 2, count - 1)) * float(differences.std(ddof=1)) / math.sqrt(count)
    return Estimate(mean, mean - margin, mean + margin, count)
