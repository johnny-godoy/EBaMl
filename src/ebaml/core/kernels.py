"""The one way to call a compiled kernel.

``ebaml.core._kernels`` is the Python module of the Rust crate ``rust/binding``. It runs the kernels of
``rust/kernels``. Each kernel is a Rust function whose Lean translation (Charon and Aeneas) refines a Lean kernel of
``proofs/kernels``, so the theorems of a proof paper hold for the code that runs (``proofs/EBaMlProofs/Kernels/``).
This module has one function for each kernel. Each function passes NumPy arrays of the dtype that the kernel reads,
and returns Python values.
"""

import math
from collections.abc import Sequence

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.core import _kernels
from ebaml.core.exceptions import OptionRangeError, UnsupportedModelError
from ebaml.core.proved_range import numbers_in_proved_range

# The tolerance of the certificate of kernels K3 and K4 covers 9 n + 3 error units of the run (n features). The
# factors below are 4 u (9 n + 3) and 2 eta (9 n + 3) of the theorem `certified_some`, with u = 2^-53 and eta = 2^-1074.
_SLACK_EXPONENT = -51
_FLOOR_EXPONENT = -1073


def group_starts(score_rows: npt.NDArray[np.float64], threshold: float) -> list[int]:
    """Run kernel K1: the first bin of each group of the greedy merge of neighbouring bins.

    The refinement theorem ``group_starts_spec`` covers every array: the binding passes the ``bin_count * width``
    scores of the array, so the kernel reads no score out of bounds and does not fail.

    Parameters
    ----------
    score_rows: npt.NDArray[np.float64]
        The scores, one row for each bin and one column for each class.
    threshold: float
        The largest change of a score inside a group.

    Returns
    -------
    list[int]
        The index of the first bin of each group, in order.

    """
    return _kernels.group_starts(np.asarray(score_rows, dtype=np.float64), threshold)


def robust_scores(
    scores: npt.NDArray[np.float64],
    deviations: npt.NDArray[np.float64],
    sign: int,
    deviation_weight: float,
    *,
    towards_outcome: bool,
) -> npt.NDArray[np.float64]:
    """Run kernel K2: the score of each bin in the direction of the outcome, moved by ``deviation_weight`` deviations.

    The score of a bin is ``sign * score - deviation_weight * deviation`` with ``towards_outcome``, and ``sign * score +
    deviation_weight * deviation`` without it. The refinement theorem ``robust_scores_spec`` covers every pair of arrays
    of one length, and ``robustScore_float_error`` bounds the error of each score by two roundings.

    Parameters
    ----------
    scores: npt.NDArray[np.float64]
        The score of each bin.
    deviations: npt.NDArray[np.float64]
        The standard deviation of the score of each bin.
    sign: int
        ``1`` if the outcome is the positive class, ``-1`` otherwise.
    deviation_weight: float
        The number of standard deviations.
    towards_outcome: bool
        Lower the scores (what is guaranteed) instead of raising them.

    Returns
    -------
    npt.NDArray[np.float64]
        The robust score of each bin.

    """
    return _kernels.robust_scores(
        np.asarray(scores, dtype=np.float64),
        np.asarray(deviations, dtype=np.float64),
        float(sign),
        deviation_weight,
        towards_outcome,
    )


@attrs.frozen
class ThresholdFeature:
    """One feature of the threshold search.

    It holds the score and the deviation of each bin, the allowed bins and the bin of the instance.
    """

    scores: npt.NDArray[np.float64]
    deviations: npt.NDArray[np.float64]
    allowed: npt.NDArray[np.bool_]
    instance_bin: int


@attrs.frozen(kw_only=True)
class ThresholdProblem:
    """The inputs of kernels K3 and K4.

    K3 (``towards_outcome=False``) finds the minimum change: the threshold is the margin ``sign * offset + Σ sign *
    score``, and the value of a feature is its drop. K4 (``towards_outcome=True``) finds the minimum sufficient reason:
    the threshold is ``-worst``, and the value of a feature is its gain. The search tests the prefixes of the order from
    the length ``first`` on.
    """

    features: Sequence[ThresholdFeature]
    sign: int
    deviation_weight: float
    offset: float
    towards_outcome: bool
    first: int


@attrs.frozen
class ThresholdAnswer:
    """The answer of kernels K3 and K4.

    ``order`` lists the features from the largest value to the smallest, and ``bins`` the lowest allowed bin of each
    feature. ``count`` is the length of the shortest prefix of the order whose sum passes the threshold, or ``None`` if
    no prefix passes it. ``total`` is the threshold base plus the sum of the first ``count`` values. ``certified`` says
    that every tested sum is clear of the threshold by the tolerance, so that the answer is the answer of the exact
    arithmetic. ``in_proved_range`` says that every input is at most ``2^900`` in size, so that the theorems cover the
    run. It is false only with ``EBAML_UNPROVEN_INPUTS=warn``. The answer is proved only if both flags are true.
    """

    order: list[int]
    bins: list[int]
    count: int | None
    total: float
    certified: bool
    in_proved_range: bool = True


def _check_features(
    features: Sequence[ThresholdFeature],
    deviation_weight: float,
    offset: float,
    *,
    reports_range: bool,
) -> bool:
    """Check the inputs that the theorems of kernels K3, K4 and K6 assume.

    Parameters
    ----------
    features: Sequence[ThresholdFeature]
        The features of the margin.
    deviation_weight: float
        The number of standard deviations.
    offset: float
        The offset of the decision.
    reports_range: bool
        Whether the result of the kernel, or the check that follows it, reports a number outside the proved range.
        Only then can ``EBAML_UNPROVEN_INPUTS=warn`` allow a number larger than ``2^900`` (``ebaml.core.proved_range``).

    Returns
    -------
    bool
        ``True`` if every number is inside the proved range. ``False`` if a number is outside it and the setting allows
        the run: the result of the kernel then has no certificate.

    Raises
    ------
    OptionRangeError
        If ``deviation_weight`` is negative or not finite.
    UnsupportedModelError
        If the arrays of a feature have two lengths or do not hold the bin of the instance, a score, a deviation or the
        offset is not finite or too large, a deviation is negative, or the bin of the instance is not allowed.

    """
    if not (math.isfinite(deviation_weight) and deviation_weight >= 0):
        msg = f"The number of standard deviations must be finite and not negative, but it is {deviation_weight}."
        raise OptionRangeError(msg)
    msg = f"The offset of the decision must be finite and at most 2^900 in size, but it is {offset}."
    proved = numbers_in_proved_range(np.array([offset]), msg, reports_range=reports_range)
    for position, feature in enumerate(features):
        if not (len(feature.scores) == len(feature.deviations) == len(feature.allowed) > feature.instance_bin >= 0):
            msg = (
                f"Feature {position} must have one deviation and one flag for each score, and the bin of its instance."
            )
            raise UnsupportedModelError(msg)
        msg = f"The scores and deviations of feature {position} must be finite and at most 2^900 in size."
        numbers = np.concatenate((feature.scores, deviation_weight * feature.deviations))
        proved &= numbers_in_proved_range(numbers, msg, reports_range=reports_range)
        if np.any(feature.deviations < 0):
            msg = f"The deviations of feature {position} must not be negative."
            raise UnsupportedModelError(msg)
        if not feature.allowed[feature.instance_bin]:
            msg = f"The bin of the instance of feature {position} must be an allowed bin."
            raise UnsupportedModelError(msg)
    return proved


def _flat_features(features: Sequence[ThresholdFeature]) -> _kernels.Features:
    """Put the arrays of the features end to end, with the first bin of each feature and the end.

    Returns
    -------
    _kernels.Features
        The arrays, whose bounds the binding checks.

    """
    widths = [len(feature.scores) for feature in features]
    return _kernels.Features(
        np.concatenate([np.asarray(feature.scores, dtype=np.float64) for feature in features] or [np.empty(0)]),
        np.concatenate([np.asarray(feature.deviations, dtype=np.float64) for feature in features] or [np.empty(0)]),
        np.concatenate([np.asarray(feature.allowed, dtype=np.bool_) for feature in features] or [np.empty(0, bool)]),
        np.concatenate(([0], np.cumsum(widths, dtype=np.uintp))).astype(np.uintp),
        np.array([feature.instance_bin for feature in features], dtype=np.uintp),
    )


def threshold_search(problem: ThresholdProblem) -> ThresholdAnswer:
    """Run kernels K3 and K4: the threshold search of the minimum change and of the minimum sufficient reason.

    For each feature, the kernel finds the first allowed bin of lowest robust score and the value of the feature. It
    sorts the features by value, from the largest to the smallest, keeps the order of equal values, and finds the
    shortest prefix from the length ``first`` on whose sum passes the threshold. The theorems ``rust_change`` and
    ``rust_sufficient`` of the paper of the local explanations prove that a certified answer is the minimum change or
    the minimum sufficient reason of the model.

    Parameters
    ----------
    problem: ThresholdProblem
        The features, the sign, ``deviation_weight``, the offset, the kernel and the first length to test.

    Returns
    -------
    ThresholdAnswer
        The order, the lowest bins, the length of the prefix, the total, the flag of the certificate and the flag of
        the proved range.

    """
    proved = _check_features(problem.features, problem.deviation_weight, problem.offset, reports_range=True)
    unit_count = 9 * len(problem.features) + 3
    order, bins, found, count, total, certified = _kernels.threshold_search(
        _flat_features(problem.features),
        float(problem.sign),
        problem.deviation_weight,
        problem.offset,
        problem.towards_outcome,
        problem.first,
        math.ldexp(unit_count, _SLACK_EXPONENT),
        math.ldexp(unit_count, _FLOOR_EXPONENT),
    )
    return ThresholdAnswer(order, bins, count if found else None, total, certified, in_proved_range=proved)


@attrs.frozen(kw_only=True)
class GainProblem:
    """The inputs of kernel K6: the features of one margin, its sign, ``deviation_weight`` and its offset."""

    features: Sequence[ThresholdFeature]
    sign: int
    deviation_weight: float
    offset: float


@attrs.frozen
class MarginGains:
    """The answer of kernel K6 for one margin of the covering problem of a sufficient reason.

    ``worst`` is the guaranteed margin when no feature keeps its value: ``sign * offset`` plus the lowest guaranteed
    score of each feature. ``gains`` holds how much each feature raises the margin when it keeps its value. ``largest``
    is the largest size of a value of the run, which gives the size of an error unit.
    """

    worst: float
    gains: list[float]
    largest: float


def gain_table(problem: GainProblem) -> MarginGains:
    """Run kernel K6: the worst case and the gain of each feature of one margin of a sufficient reason.

    The gain of a feature is its guaranteed score at the bin of the instance minus its lowest guaranteed score over the
    allowed bins. The theorem ``rust_gain_table_error`` of the paper of the local explanations bounds the error of each
    gain by five units and the error of the worst case by ``3 n + 2`` units, where ``n`` is the number of features and
    a unit is ``2 u largest + η``.

    Parameters
    ----------
    problem: GainProblem
        The features, the sign, ``deviation_weight`` and the offset of the margin.

    Returns
    -------
    MarginGains
        The worst case, the gains and the largest size of the run.

    Examples
    --------
    >>> feature = ThresholdFeature(np.array([1.0, 3.0]), np.zeros(2), np.array([True, True]), 1)
    >>> gain_table(GainProblem(features=[feature], sign=1, deviation_weight=0.0, offset=-0.5))
    MarginGains(worst=0.5, gains=[2.0], largest=3.0)

    """
    _check_features(problem.features, problem.deviation_weight, problem.offset, reports_range=False)
    worst, gains, largest = _kernels.gain_table(
        _flat_features(problem.features),
        float(problem.sign),
        problem.deviation_weight,
        problem.offset,
    )
    return MarginGains(worst, gains, largest)


@attrs.frozen(kw_only=True)
class AlternativeProblem:
    """The inputs of kernel K6 of a counterfactual: one margin's features, sign, ``deviation_weight``, offset and kind.

    With ``towards_outcome``, the counterfactual must reach a target class, and the margin must become positive. Without
    it, the counterfactual flips the decision, and the margin must become negative.
    """

    features: Sequence[ThresholdFeature]
    sign: int
    deviation_weight: float
    offset: float
    towards_outcome: bool


@attrs.frozen
class MarginAlternatives:
    """The answer of kernel K6 for one margin of the covering problem of a counterfactual.

    ``worst`` is the value that the gains must pass: ``sign * offset`` plus ``sign * score`` at the bin of the instance
    of each feature for a target class, and its negation for a flip. ``gains`` holds the gain of each allowed bin other
    than the bin of the instance, feature by feature and bin by bin. ``largest`` is the largest size of a value of the
    run.
    """

    worst: float
    gains: list[float]
    largest: float


def alternative_gains(problem: AlternativeProblem) -> MarginAlternatives:
    """Run kernel K6 of a counterfactual: the worst case of one margin and the gain of each alternative bin.

    For a target class, the gain of a bin is its guaranteed score minus ``sign * score`` at the bin of the instance. For
    a flip, it is ``sign * score`` at the bin of the instance minus the pessimistic score of the bin. The theorem
    ``rust_alternatives_error`` of the paper of the local explanations bounds the error of each gain by three units and
    the error of the worst case by ``3 n + 2`` units, where ``n`` is the number of features and a unit is ``2 u largest
    + η``. The bin of the instance is never an alternative, so the kernel reads it as allowed.

    Parameters
    ----------
    problem: AlternativeProblem
        The features, the sign, ``deviation_weight``, the offset and the kind of the counterfactual.

    Returns
    -------
    MarginAlternatives
        The worst case, the gains and the largest size of the run.

    Examples
    --------
    >>> feature = ThresholdFeature(np.array([1.0, 3.0, 2.0]), np.zeros(3), np.array([True, True, True]), 0)
    >>> alternative_gains(
    ...     AlternativeProblem(features=[feature], sign=1, deviation_weight=0.0, offset=-2.0, towards_outcome=True)
    ... )
    MarginAlternatives(worst=-1.0, gains=[2.0, 1.0], largest=3.0)

    """
    features = [
        attrs.evolve(feature, allowed=np.asarray(feature.allowed, dtype=np.bool_).copy())
        for feature in problem.features
    ]
    for feature in features:
        feature.allowed[feature.instance_bin] = True
    _check_features(features, problem.deviation_weight, problem.offset, reports_range=False)
    worst, gains, largest = _kernels.alternative_gains(
        _flat_features(features),
        float(problem.sign),
        problem.deviation_weight,
        problem.offset,
        problem.towards_outcome,
    )
    return MarginAlternatives(worst, gains, largest)


@attrs.frozen
class MarginView:
    """The scores and the deviations of one margin of a model with several classes, one value for each bin.

    ``scores`` holds the score of the winner minus the score of the rival. ``deviations`` holds the deviation of the
    winner plus the deviation of the rival.
    """

    scores: npt.NDArray[np.float64]
    deviations: npt.NDArray[np.float64]


def margin_view(
    scores: npt.NDArray[np.floating],
    deviations: npt.NDArray[np.floating],
    columns: tuple[int, int],
) -> MarginView:
    """Run kernel K6 of a margin: the difference of the scores and the sum of the deviations of two classes.

    An EBM stores no covariance between two classes. The sum of the two deviations bounds the deviation of the
    difference for every correlation (Lemma 12 of the paper of the local explanations). The theorem
    ``rust_margin_view_error`` bounds each difference and each sum by one rounding, and it shows that the rounded sum
    plus that rounding still bounds the deviation of the difference.

    Parameters
    ----------
    scores: npt.NDArray[np.floating]
        The scores, one row for each bin and one column for each class.
    deviations: npt.NDArray[np.floating]
        The standard deviations of the scores, in the shape of ``scores``.
    columns: tuple[int, int]
        The winner and the rival that the margin compares.

    Returns
    -------
    MarginView
        The difference of the scores and the sum of the deviations of each bin.

    Examples
    --------
    >>> view = margin_view(np.array([[3.0, 1.0], [1.0, 2.0]]), np.array([[0.5, 0.25], [0.25, 0.25]]), (0, 1))
    >>> view.scores.tolist(), view.deviations.tolist()
    ([2.0, -1.0], [0.75, 0.5])

    """
    winner, rival = columns
    score_columns = np.asarray(scores, dtype=np.float64)
    deviation_columns = np.asarray(deviations, dtype=np.float64)
    differences, sums = _kernels.margin_view(
        score_columns[:, winner],
        score_columns[:, rival],
        deviation_columns[:, winner],
        deviation_columns[:, rival],
    )
    return MarginView(differences, sums)


# The theorem `rust_cost_bound_error` reads a product at most 2^1000 in size.
_LARGEST_FACTOR = 2.0**500


def cost_bound(count: float, cheapest: float) -> float:
    """Run kernel K10: a number of changes that every plan needs, times the cheapest cost of a change.

    The theorem ``rust_cost_bound_error`` of the paper of the local explanations proves that the result is the exact
    product rounded once, and ``rust_cost_bound_exact`` that it is at most the cost of every plan when the exact
    product is a binary64 number, as it is for a cheapest cost of ``1``.

    Parameters
    ----------
    count: float
        The number of changes, or a cost.
    cheapest: float
        The cheapest cost of a change, or the cost of one change.

    Returns
    -------
    float
        The product.

    Raises
    ------
    UnsupportedModelError
        If a factor is not finite, is negative, or is larger than 2^500.

    Examples
    --------
    >>> cost_bound(3.0, 0.5)
    1.5

    """
    if not all(0 <= factor <= _LARGEST_FACTOR for factor in (count, cheapest)):
        msg = "A cost and a number of changes must be finite, at least 0 and at most 2^500."
        raise UnsupportedModelError(msg)
    return _kernels.cost_bound(count, cheapest)


@attrs.frozen
class MarginChoice:
    """The answer of kernel K5: the margin with the fewest changes, and whether that choice is certified.

    ``margin`` is the position of the first margin whose answer has the fewest changes, or ``None`` if no margin has
    an answer. ``certified`` says that the answer of every margin is certified, so that the choice is the minimum over
    the margins of the exact arithmetic. ``in_proved_range`` says that the inputs of every margin are in the proved
    range (``ThresholdAnswer``).
    """

    margin: int | None
    certified: bool
    in_proved_range: bool = True


def exclude_bins(reachable: npt.NDArray[np.bool_], used: Sequence[int]) -> npt.NDArray[np.bool_]:
    """Run kernel K12: the reachable bins of a feature after a plan of the diverse plans.

    A bin stays reachable if it was reachable and the plan does not move the feature to it. The theorem
    ``rust_exclude_bins_after`` of the recourse paper proves that the masks after each plan are the limits of its
    Theorem 3, so the next plan uses no change of an earlier plan.

    Parameters
    ----------
    reachable: npt.NDArray[np.bool_]
        Whether each bin of the feature is reachable.
    used: Sequence[int]
        The bins that the changes of the plan move the feature to.

    Returns
    -------
    npt.NDArray[np.bool_]
        Whether each bin is reachable after the plan.

    Examples
    --------
    >>> exclude_bins(np.array([True, False, True]), [2]).tolist()
    [True, False, False]

    """
    return np.array(_kernels.exclude_bins(np.asarray(reachable, dtype=np.bool_).tolist(), list(used)), dtype=np.bool_)


# The largest size of a score that the centring accepts. The sum of a bin then stays far below the overflow threshold
# of binary64 for fewer than 2^500 classes, and each difference of a score and a mean is below it too, which the
# theorem `rust_centre_rows_value` needs.
_LARGEST_SCORE = 2.0**500


def centre_rows(scores: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Run kernel K13: subtract from each score the mean of the scores of its bin over the classes.

    The sum of a bin adds the scores from the first class to the last. The theorem ``rust_centre_rows_difference`` of
    the paper of the multiclass scores proves that the difference of the centred scores of two classes is within the
    two rounding errors of the subtractions of the difference of the scores. NumPy adds in the same order for fewer
    than 8 classes, so the result is then the same as ``scores - scores.mean(axis=1, keepdims=True)``.

    Parameters
    ----------
    scores: npt.NDArray[np.float64]
        The scores, one row for each bin and one column for each class.

    Returns
    -------
    npt.NDArray[np.float64]
        The centred scores, with the shape of ``scores``.

    Raises
    ------
    UnsupportedModelError
        If a score is not finite, or is larger than 2^500 in size.

    Examples
    --------
    >>> centre_rows(np.array([[1.0, 2.0, 6.0], [0.5, 0.5, 2.0]])).tolist()
    [[-2.0, -1.0, 3.0], [-0.5, -0.5, 1.0]]

    """
    if not np.all(np.abs(scores) <= _LARGEST_SCORE):  # false for a NaN and for an infinity, too
        msg = "The scores of a multiclass graph must be finite and at most 2^500 in size."
        raise UnsupportedModelError(msg)
    return np.array(_kernels.centre_scores(scores), dtype=np.float64).reshape(scores.shape)


def smallest_margin(answers: Sequence[ThresholdAnswer]) -> MarginChoice:
    """Choose the margin of a decision whose answer of kernel K3 has the fewest changes, with kernel K5.

    A decision with several margins fails when one margin fails, so its minimum change is the smallest of the minimum
    changes of its margins. The first margin wins on a tie. If the answer of every margin is certified, the choice is
    the minimum change of the decision: ``rust_minimum``, ``smallest_margin_spec`` and ``smallest_inside`` or
    ``smallest_class`` of ``proofs/papers/local-explanations/paper.typ`` prove it.

    Parameters
    ----------
    answers: Sequence[ThresholdAnswer]
        The answer of kernel K3 for each margin, in the order of the margins.

    Returns
    -------
    MarginChoice
        The chosen margin, the flag of the certificate and the flag of the proved range.

    Examples
    --------
    >>> answer = ThresholdAnswer(order=[0], bins=[1], count=1, total=-0.5, certified=True)
    >>> none = ThresholdAnswer(order=[0], bins=[1], count=None, total=1.0, certified=True)
    >>> smallest_margin([none, answer])
    MarginChoice(margin=1, certified=True, in_proved_range=True)

    """
    found, margin, certified = _kernels.smallest_margin(
        [answer.count is not None for answer in answers],
        [answer.count or 0 for answer in answers],
        [answer.certified for answer in answers],
    )
    in_proved_range = all(answer.in_proved_range for answer in answers)
    return MarginChoice(margin if found else None, certified, in_proved_range=in_proved_range)
