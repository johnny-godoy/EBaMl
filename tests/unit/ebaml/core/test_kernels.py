"""Tests of the binding of the compiled kernels."""

import itertools
import math
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ebaml.core import kernels
from ebaml.core.exceptions import OptionRangeError, UnprovenInputWarning, UnsupportedModelError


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


def test_the_kernel_of_the_robust_scores_moves_each_score_by_the_deviation_weight() -> None:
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
    deviation_weight=st.floats(min_value=0.0, max_value=10.0),
    sign=st.sampled_from([1, -1]),
    towards_outcome=st.booleans(),
)
def test_each_robust_score_is_within_two_roundings_of_the_exact_score(
    score: float,
    deviation: float,
    deviation_weight: float,
    sign: int,
    *,
    towards_outcome: bool,
) -> None:
    # robustScore_float_error: half a unit in the last place of the exact product, and of the rounded sum
    (robust,) = kernels.robust_scores(
        np.array([score]),
        np.array([deviation]),
        sign,
        deviation_weight,
        towards_outcome=towards_outcome,
    )
    product = Fraction(deviation_weight) * Fraction(deviation)
    signed = sign * Fraction(score)
    rounded_product = Fraction(deviation_weight * deviation)
    combined = signed - rounded_product if towards_outcome else signed + rounded_product
    exact = signed - product if towards_outcome else signed + product
    assert abs(Fraction(float(robust)) - exact) <= _half_quantum(product) + _half_quantum(combined)


def _feature(scores: list[float], instance_bin: int, deviations: list[float] | None = None) -> kernels.ThresholdFeature:
    """Build a feature of the threshold search with every bin allowed.

    Returns
    -------
    kernels.ThresholdFeature
        The feature.

    """
    return kernels.ThresholdFeature(
        np.array(scores),
        np.array(deviations or [0.0] * len(scores)),
        np.ones(len(scores), dtype=np.bool_),
        instance_bin,
    )


def _problem(
    features: list[kernels.ThresholdFeature],
    offset: float,
    *,
    towards_outcome: bool,
    deviation_weight: float = 0.0,
) -> kernels.ThresholdProblem:
    """Build a problem of the threshold search with the sign 1.

    Returns
    -------
    kernels.ThresholdProblem
        The problem. K3 (``towards_outcome=False``) tests from one feature on, and K4 from none.

    """
    return kernels.ThresholdProblem(
        features=features,
        sign=1,
        deviation_weight=deviation_weight,
        offset=offset,
        towards_outcome=towards_outcome,
        first=0 if towards_outcome else 1,
    )


def test_the_threshold_search_finds_the_fewest_changes_that_flip_the_margin() -> None:
    # the margin is 1 + 2 + 0.5 = 3.5; the drops are 2 - (-1) = 3 and 0.5 - (-1.5) = 2, so one change leaves 0.5
    features = [_feature([2.0, 0.0, -1.0], 0), _feature([0.0, -1.5, 0.5], 2)]
    answer = kernels.threshold_search(_problem(features, 1.0, towards_outcome=False))
    assert answer == kernels.ThresholdAnswer(order=[0, 1], bins=[2, 1], count=2, total=answer.total, certified=True)


def test_the_threshold_search_finds_the_fewest_known_features_that_fix_the_margin() -> None:
    # the worst case is -1 - 1 = -2 below the offset 0.5; the gains are 3 and 1, so one known feature gives 1.5
    features = [_feature([0.0, -1.0], 0), _feature([2.0, -1.0], 0)]
    answer = kernels.threshold_search(_problem(features, 0.5, towards_outcome=True))
    assert answer == kernels.ThresholdAnswer(order=[1, 0], bins=[1, 1], count=1, total=1.5, certified=True)


def test_the_threshold_search_does_not_certify_a_sum_on_the_threshold() -> None:
    # the worst case is exactly 0, so the empty set fails by no margin that the arithmetic can trust
    answer = kernels.threshold_search(_problem([_feature([0.0, 1.0], 1)], 0.0, towards_outcome=True))
    assert (answer.count, answer.certified) == (1, False)


def test_the_threshold_search_certifies_that_no_set_passes_a_clear_threshold() -> None:
    answer = kernels.threshold_search(_problem([_feature([0.0, -1.0], 0)], -5.0, towards_outcome=True))
    assert (answer.count, answer.certified) == (None, True)


def test_the_threshold_search_of_no_feature_tests_only_the_offset() -> None:
    assert kernels.threshold_search(_problem([], 1.0, towards_outcome=True)).count == 0
    assert kernels.threshold_search(_problem([], 1.0, towards_outcome=False)).count is None


def test_the_threshold_search_reads_arrays_that_are_not_contiguous() -> None:
    table = np.array([[2.0, 0.0], [0.0, 0.0], [-1.0, 0.0]])
    feature = kernels.ThresholdFeature(table[:, 0], table[:, 1], np.ones(3, dtype=np.bool_), 0)
    assert kernels.threshold_search(_problem([feature], 0.5, towards_outcome=False)).count == 1


def test_the_threshold_search_skips_a_bin_that_is_not_allowed() -> None:
    feature = kernels.ThresholdFeature(np.array([2.0, -9.0, -1.0]), np.zeros(3), np.array([True, False, True]), 0)
    assert kernels.threshold_search(_problem([feature], 0.0, towards_outcome=False)).bins == [2]


def test_the_threshold_search_gives_the_same_answer_from_many_threads() -> None:
    random_generator = np.random.default_rng(0)
    features = [_feature(random_generator.normal(size=5).tolist(), 2) for _ in range(16)]
    problem = _problem(features, 0.3, towards_outcome=False)
    expected = kernels.threshold_search(problem)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(kernels.threshold_search, problem) for _ in range(200)]
        assert all(future.result() == expected for future in futures)


@pytest.mark.parametrize("deviation_weight", [-1.0, math.inf, math.nan])
def test_the_threshold_search_rejects_a_number_of_deviations_out_of_range(deviation_weight: float) -> None:
    with pytest.raises(OptionRangeError, match="standard deviations"):
        kernels.threshold_search(
            _problem([_feature([0.0], 0)], 0.0, towards_outcome=True, deviation_weight=deviation_weight),
        )


@pytest.mark.parametrize("offset", [math.inf, 2.0**901])
def test_the_threshold_search_rejects_an_offset_out_of_range(offset: float) -> None:
    with pytest.raises(UnsupportedModelError, match="offset"):
        kernels.threshold_search(_problem([_feature([0.0], 0)], offset, towards_outcome=True))


@pytest.mark.parametrize(
    ("feature", "message"),
    [
        (kernels.ThresholdFeature(np.zeros(2), np.zeros(3), np.ones(2, dtype=np.bool_), 0), "one deviation"),
        (kernels.ThresholdFeature(np.zeros(2), np.zeros(2), np.ones(2, dtype=np.bool_), 2), "one deviation"),
        (_feature([math.nan, 0.0], 0), "finite"),
        (_feature([2.0**901, 0.0], 0), "finite"),
        (_feature([0.0, 0.0], 0, [-1.0, 0.0]), "not be negative"),
        (kernels.ThresholdFeature(np.zeros(2), np.zeros(2), np.array([False, True]), 0), "allowed bin"),
    ],
)
def test_the_threshold_search_rejects_a_feature_that_the_proof_does_not_cover(
    feature: kernels.ThresholdFeature,
    message: str,
) -> None:
    with pytest.raises(UnsupportedModelError, match=message):
        kernels.threshold_search(_problem([feature], 0.0, towards_outcome=True))


def _exact_count(problem: kernels.ThresholdProblem) -> int | None:
    """Find the answer of the threshold search in exact arithmetic, from the definition and with no sort of floats.

    Returns
    -------
    int | None
        The fewest features whose values pass the threshold, from ``problem.first`` on, or None.

    """
    direction = -1 if problem.towards_outcome else 1
    deviation_weight = Fraction(problem.deviation_weight)
    values = []
    base = Fraction(problem.offset) * problem.sign
    for feature in problem.features:
        robust = [
            problem.sign * Fraction(score) + direction * deviation_weight * Fraction(deviation)
            for score, deviation, allowed in zip(feature.scores, feature.deviations, feature.allowed, strict=True)
            if allowed
        ]
        lowest = min(robust)
        instance = problem.sign * Fraction(feature.scores[feature.instance_bin])
        anchor = (
            instance - deviation_weight * Fraction(feature.deviations[feature.instance_bin])
            if problem.towards_outcome
            else instance
        )
        values.append(anchor - lowest)
        base += lowest if problem.towards_outcome else instance
    values.sort(reverse=True)
    for count in range(problem.first, len(values) + 1):
        total = sum(values[:count], Fraction(0))
        if (base + total > 0) if problem.towards_outcome else (base - total < 0):
            return count
    return None


_SMALL = st.floats(allow_nan=False, allow_infinity=False, min_value=-100.0, max_value=100.0)


@st.composite
def _threshold_problems(draw: st.DrawFn) -> kernels.ThresholdProblem:
    feature_count = draw(st.integers(min_value=0, max_value=4))
    features = []
    for _ in range(feature_count):
        width = draw(st.integers(min_value=1, max_value=4))
        scores = draw(st.lists(_SMALL, min_size=width, max_size=width))
        deviations = draw(st.lists(_SMALL.map(abs), min_size=width, max_size=width))
        instance_bin = draw(st.integers(min_value=0, max_value=width - 1))
        allowed = draw(st.lists(st.booleans(), min_size=width, max_size=width))
        allowed[instance_bin] = True
        features.append(
            kernels.ThresholdFeature(np.array(scores), np.array(deviations), np.array(allowed), instance_bin),
        )
    towards_outcome = draw(st.booleans())
    return kernels.ThresholdProblem(
        features=features,
        sign=draw(st.sampled_from([1, -1])),
        deviation_weight=draw(st.floats(min_value=0.0, max_value=3.0)),
        offset=draw(_SMALL),
        towards_outcome=towards_outcome,
        first=0 if towards_outcome else 1,
    )


@given(problem=_threshold_problems())
def test_a_certified_answer_of_the_threshold_search_is_the_exact_answer(problem: kernels.ThresholdProblem) -> None:
    # rust_change and rust_sufficient: a certified answer is the answer of the exact arithmetic
    answer = kernels.threshold_search(problem)
    if answer.certified:
        assert answer.count == _exact_count(problem)


def _gain_problem(features: list[kernels.ThresholdFeature], offset: float) -> kernels.GainProblem:
    return kernels.GainProblem(features=features, sign=1, deviation_weight=0.0, offset=offset)


def test_the_gain_table_has_the_worst_case_and_the_gain_of_each_feature() -> None:
    # the lowest scores are -1 and -1, so the worst case is 0.5 - 2; the gains are 0 - (-1) and 2 - (-1)
    features = [_feature([0.0, -1.0], 0), _feature([2.0, -1.0], 0)]
    table = kernels.gain_table(_gain_problem(features, 0.5))
    assert table == kernels.MarginGains(worst=-1.5, gains=[1.0, 3.0], largest=3.0)


def test_the_gain_table_of_no_feature_is_the_offset() -> None:
    assert kernels.gain_table(_gain_problem([], -2.0)) == kernels.MarginGains(worst=-2.0, gains=[], largest=2.0)


def test_the_gain_table_skips_a_bin_that_is_not_allowed() -> None:
    feature = kernels.ThresholdFeature(np.array([2.0, -9.0, -1.0]), np.zeros(3), np.array([True, False, True]), 0)
    assert kernels.gain_table(_gain_problem([feature], 0.0)).gains == [3.0]


def test_the_gain_table_reads_arrays_that_are_not_contiguous() -> None:
    table = np.array([[2.0, 0.0], [0.0, 0.0], [-1.0, 0.0]])
    feature = kernels.ThresholdFeature(table[:, 0], table[:, 1], np.ones(3, dtype=np.bool_), 0)
    assert kernels.gain_table(_gain_problem([feature], 0.0)).gains == [3.0]


def test_the_gain_table_is_the_same_from_many_threads() -> None:
    random_generator = np.random.default_rng(0)
    problem = _gain_problem([_feature(random_generator.normal(size=5).tolist(), 2) for _ in range(16)], 0.3)
    expected = kernels.gain_table(problem)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(kernels.gain_table, problem) for _ in range(200)]
        assert all(future.result() == expected for future in futures)


def test_the_gain_table_rejects_a_feature_that_the_proof_does_not_cover() -> None:
    with pytest.raises(UnsupportedModelError, match="finite"):
        kernels.gain_table(_gain_problem([_feature([math.nan, 0.0], 0)], 0.0))


def _alternative_problem(
    features: list[kernels.ThresholdFeature],
    offset: float,
    *,
    sign: int = 1,
    towards_outcome: bool = True,
) -> kernels.AlternativeProblem:
    return kernels.AlternativeProblem(
        features=features,
        sign=sign,
        deviation_weight=0.0,
        offset=offset,
        towards_outcome=towards_outcome,
    )


def test_the_alternatives_of_a_target_class_gain_the_score_of_the_bin_minus_the_score_of_the_instance() -> None:
    # the scores at the instance are 1 and 0, so the worst case is -2 + 1 + 0; the gains are 3 - 1, 2 - 1 and -1 - 0
    features = [_feature([1.0, 3.0, 2.0], 0), _feature([-1.0, 0.0], 1)]
    table = kernels.alternative_gains(_alternative_problem(features, -2.0))
    assert table == kernels.MarginAlternatives(worst=-1.0, gains=[2.0, 1.0, -1.0], largest=3.0)


def test_the_alternatives_of_a_flip_gain_the_score_of_the_instance_minus_the_score_of_the_bin() -> None:
    # the signed margin is -0.5 + -1 = -1.5, so the worst case is 1.5; the gains are -1 - (-3) and -1 - 0
    feature = _feature([1.0, 3.0, 0.0], 0)
    table = kernels.alternative_gains(_alternative_problem([feature], 0.5, sign=-1, towards_outcome=False))
    assert table == kernels.MarginAlternatives(worst=1.5, gains=[2.0, -1.0], largest=3.0)


def test_the_alternatives_of_no_feature_have_the_signed_offset_as_the_worst_case() -> None:
    table = kernels.alternative_gains(_alternative_problem([], 2.0, sign=-1, towards_outcome=False))
    assert table == kernels.MarginAlternatives(worst=2.0, gains=[], largest=2.0)


def test_the_alternatives_skip_a_bin_that_is_not_allowed_but_not_an_instance_bin_that_is_not_allowed() -> None:
    feature = kernels.ThresholdFeature(np.array([2.0, -9.0, -1.0]), np.zeros(3), np.array([False, False, True]), 0)
    table = kernels.alternative_gains(_alternative_problem([feature], 0.0))
    # the largest size counts the score of every bin, -9 included
    assert table == kernels.MarginAlternatives(worst=2.0, gains=[-3.0], largest=9.0)
    assert not feature.allowed[0]


def test_the_alternatives_are_the_same_from_many_threads() -> None:
    random_generator = np.random.default_rng(0)
    problem = _alternative_problem([_feature(random_generator.normal(size=5).tolist(), 2) for _ in range(16)], 0.3)
    expected = kernels.alternative_gains(problem)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(kernels.alternative_gains, problem) for _ in range(200)]
        assert all(future.result() == expected for future in futures)


def test_the_alternatives_reject_a_feature_that_the_proof_does_not_cover() -> None:
    with pytest.raises(UnsupportedModelError, match="finite"):
        kernels.alternative_gains(_alternative_problem([_feature([math.nan, 0.0], 0)], 0.0))


@given(problem=_threshold_problems())
def test_the_alternatives_are_the_floating_point_numbers_of_their_definition(
    problem: kernels.ThresholdProblem,
) -> None:
    # the Lean kernel alternativeGains, which alternative_gains_spec proves that the Rust kernel computes
    table = kernels.alternative_gains(
        kernels.AlternativeProblem(
            features=problem.features,
            sign=problem.sign,
            deviation_weight=problem.deviation_weight,
            offset=problem.offset,
            towards_outcome=problem.towards_outcome,
        ),
    )
    sign = float(problem.sign)
    total = 0.0
    gains: list[float] = []
    for feature in problem.features:
        anchor = sign * float(feature.scores[feature.instance_bin])
        total += anchor
        for bin_index, (score, deviation) in enumerate(
            zip(feature.scores.tolist(), feature.deviations.tolist(), strict=True),
        ):
            if feature.allowed[bin_index] and bin_index != feature.instance_bin:
                moved = problem.deviation_weight * deviation
                robust = sign * score - moved if problem.towards_outcome else sign * score + moved
                gains.append(robust - anchor if problem.towards_outcome else anchor - robust)
    base = sign * problem.offset + total
    assert table.worst == (base if problem.towards_outcome else 0.0 - base)
    assert table.gains == gains


_UNIT_ROUNDOFF = Fraction(1, 2**53)
_SMALLEST_SUBNORMAL = Fraction(1, 2**1074)


@given(problem=_threshold_problems())
def test_each_gain_and_the_worst_case_are_within_the_error_bound_of_the_exact_numbers(
    problem: kernels.ThresholdProblem,
) -> None:
    # rust_gain_table_error: five units for a gain and 3 n + 2 units for the worst case, a unit being 2 u largest + η
    table = kernels.gain_table(
        kernels.GainProblem(
            features=problem.features,
            sign=problem.sign,
            deviation_weight=problem.deviation_weight,
            offset=problem.offset,
        ),
    )
    deviation_weight = Fraction(problem.deviation_weight)
    lowest_scores: list[Fraction] = []
    anchors: list[Fraction] = []
    for feature in problem.features:
        guaranteed = [
            problem.sign * Fraction(score) - deviation_weight * Fraction(deviation)
            for score, deviation in zip(feature.scores, feature.deviations, strict=True)
        ]
        lowest_scores.append(min(score for score, allowed in zip(guaranteed, feature.allowed, strict=True) if allowed))
        anchors.append(guaranteed[feature.instance_bin])
    unit = 2 * _UNIT_ROUNDOFF * Fraction(table.largest) + _SMALLEST_SUBNORMAL
    exact_worst = problem.sign * Fraction(problem.offset) + sum(lowest_scores, Fraction(0))
    assert abs(Fraction(table.worst) - exact_worst) <= (3 * len(problem.features) + 2) * unit
    for gain, anchor, lowest in zip(table.gains, anchors, lowest_scores, strict=True):
        assert abs(Fraction(gain) - (anchor - lowest)) <= 5 * unit


@given(problem=_threshold_problems())
def test_each_alternative_gain_and_the_worst_case_are_within_the_error_bound_of_the_exact_numbers(
    problem: kernels.ThresholdProblem,
) -> None:
    # rust_alternatives_error: three units for a gain and 3 n + 2 units for the worst case, a unit being 2 u largest + η
    table = kernels.alternative_gains(
        kernels.AlternativeProblem(
            features=problem.features,
            sign=problem.sign,
            deviation_weight=problem.deviation_weight,
            offset=problem.offset,
            towards_outcome=problem.towards_outcome,
        ),
    )
    deviation_weight = Fraction(problem.deviation_weight)
    exact_gains: list[Fraction] = []
    anchors: list[Fraction] = []
    for feature in problem.features:
        anchor = problem.sign * Fraction(feature.scores[feature.instance_bin])
        anchors.append(anchor)
        for bin_index, (score, deviation) in enumerate(zip(feature.scores, feature.deviations, strict=True)):
            if feature.allowed[bin_index] and bin_index != feature.instance_bin:
                moved = deviation_weight * Fraction(deviation)
                if problem.towards_outcome:
                    exact_gains.append(problem.sign * Fraction(score) - moved - anchor)
                else:
                    exact_gains.append(anchor - (problem.sign * Fraction(score) + moved))
    unit = 2 * _UNIT_ROUNDOFF * Fraction(table.largest) + _SMALLEST_SUBNORMAL
    exact_base = problem.sign * Fraction(problem.offset) + sum(anchors, Fraction(0))
    exact_worst = exact_base if problem.towards_outcome else -exact_base
    assert abs(Fraction(table.worst) - exact_worst) <= (3 * len(problem.features) + 2) * unit
    assert len(table.gains) == len(exact_gains)
    for gain, exact_gain in zip(table.gains, exact_gains, strict=True):
        assert abs(Fraction(gain) - exact_gain) <= 3 * unit


def test_the_view_of_a_margin_subtracts_the_scores_and_adds_the_deviations() -> None:
    view = kernels.margin_view(
        np.array([[3.0, 1.0, 0.0], [1.0, 2.0, 0.0]]),
        np.array([[0.5, 9.0, 0.25], [0.25, 9.0, 0.25]]),
        (0, 2),
    )
    assert view.scores.tolist() == [3.0, 1.0]
    assert view.deviations.tolist() == [0.75, 0.5]


def test_the_view_of_a_margin_of_no_bin_is_empty() -> None:
    view = kernels.margin_view(np.empty((0, 2)), np.empty((0, 2)), (1, 0))
    assert view.scores.size == view.deviations.size == 0


def test_the_kernel_of_the_view_of_a_margin_rejects_arrays_of_two_lengths() -> None:
    with pytest.raises(ValueError, match="four arrays of one length"):
        kernels._kernels.margin_view(np.zeros(2), np.zeros(2), np.zeros(1), np.zeros(2))


_finite_values = st.floats(min_value=-1e300, max_value=1e300, allow_nan=False, allow_subnormal=True)
_deviation_values = st.floats(min_value=0.0, max_value=1e300, allow_nan=False, allow_subnormal=True)


@given(
    rows=st.lists(st.tuples(_finite_values, _finite_values, _deviation_values, _deviation_values), max_size=8),
)
def test_the_view_of_a_margin_is_within_one_rounding_and_its_deviation_bounds_the_exact_deviation(
    rows: list[tuple[float, float, float, float]],
) -> None:
    # rust_margin_view_error: one rounding u |x| + η / 2 of each exact value; the rounded sum plus that rounding is at
    # least the exact sum, so it bounds the deviation of the difference for every correlation (sd_sum_bound_of_le)
    scores = np.array([[winner, rival] for winner, rival, _, _ in rows]).reshape(-1, 2)
    deviations = np.array([[winner, rival] for _, _, winner, rival in rows]).reshape(-1, 2)
    view = kernels.margin_view(scores, deviations, (0, 1))
    for (winner, rival, winner_deviation, rival_deviation), difference, deviation_sum in zip(
        rows,
        view.scores.tolist(),
        view.deviations.tolist(),
        strict=True,
    ):
        exact_difference = Fraction(winner) - Fraction(rival)
        exact_sum = Fraction(winner_deviation) + Fraction(rival_deviation)
        assert abs(Fraction(difference) - exact_difference) <= (
            _UNIT_ROUNDOFF * abs(exact_difference) + _SMALLEST_SUBNORMAL / 2
        )
        error = _UNIT_ROUNDOFF * exact_sum + _SMALLEST_SUBNORMAL / 2
        assert abs(Fraction(deviation_sum) - exact_sum) <= error
        assert exact_sum <= Fraction(deviation_sum) + error


def _answer(count: int | None, *, certified: bool = True) -> kernels.ThresholdAnswer:
    return kernels.ThresholdAnswer(order=[0], bins=[0], count=count, total=0.0, certified=certified)


def test_the_choice_of_the_margin_takes_the_fewest_changes_and_the_first_margin_on_a_tie() -> None:
    answers = [_answer(3), _answer(None), _answer(2), _answer(2)]
    assert kernels.smallest_margin(answers) == kernels.MarginChoice(margin=2, certified=True)


def test_the_choice_of_the_margin_is_certified_only_if_every_margin_is_certified() -> None:
    # the answer of the second margin is not certified, so a change of fewer features could flip it
    answers = [_answer(1), _answer(None, certified=False)]
    assert kernels.smallest_margin(answers) == kernels.MarginChoice(margin=0, certified=False)


def test_the_choice_of_the_margin_has_no_margin_when_no_margin_has_an_answer() -> None:
    assert kernels.smallest_margin([_answer(None), _answer(None)]) == kernels.MarginChoice(margin=None, certified=True)
    assert kernels.smallest_margin([]) == kernels.MarginChoice(margin=None, certified=True)


def test_the_kernel_of_the_choice_of_the_margin_rejects_lists_of_two_lengths() -> None:
    with pytest.raises(ValueError, match="one count and one flag for each margin"):
        kernels._kernels.smallest_margin([True, False], [1], [True, True])


@given(
    answers=st.lists(
        st.builds(_answer, st.none() | st.integers(0, 5), certified=st.booleans()),
        max_size=6,
    ),
)
def test_the_choice_of_the_margin_is_the_first_margin_with_the_fewest_changes(
    answers: list[kernels.ThresholdAnswer],
) -> None:
    counts = [answer.count for answer in answers if answer.count is not None]
    choice = kernels.smallest_margin(answers)
    expected = None if not counts else [answer.count for answer in answers].index(min(counts))
    assert choice == kernels.MarginChoice(expected, all(answer.certified for answer in answers))


def test_the_check_of_a_cover_adds_the_gains_of_the_picked_rows_to_each_margin() -> None:
    check = kernels.cover_check(np.array([-1.0, -2.0]), np.array([[2.0, 0.5], [0.25, 3.0]]), [1, 0])
    assert check == kernels.CoverCheck([1.25, 1.5], sufficient=True, certified=True)


def test_the_check_of_a_cover_finds_a_margin_of_zero_insufficient_and_uncertified() -> None:
    check = kernels.cover_check(np.array([-1.0]), np.array([[1.0]]), [0])
    assert (check.sufficient, check.certified) == (False, False)


def test_the_check_of_a_cover_does_not_certify_a_margin_inside_its_error_bound() -> None:
    check = kernels.cover_check(np.array([-1.0]), np.array([[1.0 + 2.0**-52]]), [0])
    assert (check.sufficient, check.certified) == (True, False)


@pytest.mark.parametrize("bad", [math.inf, math.nan, 2.0**901])
def test_the_check_of_a_cover_rejects_a_gain_that_is_not_finite_or_too_large(bad: float) -> None:
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        kernels.cover_check(np.array([-1.0]), np.array([[bad]]), [0])


def test_the_check_of_a_cover_rejects_a_worst_case_that_is_too_large() -> None:
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        kernels.cover_check(np.array([2.0**901]), np.array([[1.0]]), [])


def test_the_kernel_of_the_check_of_a_cover_rejects_a_worst_case_for_each_of_two_column_counts() -> None:
    with pytest.raises(ValueError, match="1 worst cases and 2 columns"):
        kernels.cover_check(np.array([-1.0]), np.array([[1.0, 2.0]]), [])


def test_the_kernel_of_the_check_of_a_cover_rejects_a_choice_that_is_not_a_row() -> None:
    with pytest.raises(ValueError, match="the choice 1 is not one of the 1 rows"):
        kernels.cover_check(np.array([-1.0]), np.array([[1.0]]), [1])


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
    check = kernels.cover_check(worst, gains, rows)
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
    assert kernels.prune_cover(np.array([-1.0, -1.0]), gains, [2, 0, 1]) == [2]


def test_the_removal_pass_keeps_a_set_that_is_not_sufficient() -> None:
    assert kernels.prune_cover(np.array([-1.0]), np.array([[0.5], [0.25]]), [1, 0]) == [1, 0]


def test_the_removal_pass_rejects_a_gain_that_is_not_finite() -> None:
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        kernels.prune_cover(np.array([-1.0]), np.array([[math.nan]]), [0])


def test_the_kernel_of_the_removal_pass_rejects_a_choice_that_is_not_a_row() -> None:
    with pytest.raises(ValueError, match="the choice 2 is not one of the 1 rows"):
        kernels.prune_cover(np.array([-1.0]), np.array([[1.0]]), [2])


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
    kept = kernels.prune_cover(worst, gains, rows)
    assert kept == [row for row in rows if row in kept]
    if kernels.cover_check(worst, gains, rows).sufficient:
        assert kernels.cover_check(worst, gains, kept).sufficient
        for row in kept:
            assert not kernels.cover_check(worst, gains, [other for other in kept if other != row]).sufficient


def test_the_reduction_removes_the_rows_with_no_positive_gain_and_the_dominated_rows() -> None:
    gains = np.array([[2.0], [1.0], [2.0], [0.0], [-1.0]])
    assert kernels.reduce_cover(gains, [0, 3, 4, 5]) == [0]


def test_the_reduction_keeps_rows_that_no_row_of_their_own_group_dominates() -> None:
    gains = np.array([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]])
    assert kernels.reduce_cover(gains, [0, 2, 3]) == [0, 1, 2]


def test_the_reduction_rejects_a_gain_that_is_not_finite() -> None:
    with pytest.raises(UnsupportedModelError, match="must be finite"):
        kernels.reduce_cover(np.array([[math.inf]]), [0, 1])


@pytest.mark.parametrize("bounds", [[0, 2, 1], [0, 3]])
def test_the_kernel_of_the_reduction_rejects_bounds_that_decrease_or_pass_the_rows(bounds: list[int]) -> None:
    with pytest.raises(ValueError, match="bounds of the groups that do not decrease"):
        kernels.reduce_cover(np.array([[1.0], [2.0]]), bounds)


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
    assert kernels.reduce_cover(gains, bounds) == expected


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
    assert kernels.cover_status(size, 2, by_size=by_size, proved=proved, certified=certified) == code


@pytest.mark.parametrize(("count", "cheapest"), [(-1.0, 1.0), (1.0, math.inf), (1.0, math.nan), (2.0**501, 1.0)])
def test_the_bound_of_the_cost_rejects_a_factor_outside_its_theorem(count: float, cheapest: float) -> None:
    with pytest.raises(UnsupportedModelError, match="at most 2\\^500"):
        kernels.cost_bound(count, cheapest)


@given(
    count=st.integers(min_value=0, max_value=2**20),
    cheapest=st.floats(min_value=0.0, max_value=2.0**400, allow_nan=False),
)
def test_the_bound_of_the_cost_is_the_exact_product_rounded_once(count: int, cheapest: float) -> None:
    result = kernels.cost_bound(float(count), cheapest)
    exact = Fraction(count) * Fraction(cheapest)
    assert abs(Fraction(result) - exact) <= exact / 2**53 + Fraction(1, 2**1075)


@given(count=st.integers(min_value=0, max_value=2**52))
def test_the_bound_of_the_cost_of_unit_costs_is_the_count(count: int) -> None:
    assert Fraction(kernels.cost_bound(float(count), 1.0)) == count


def test_the_bins_of_a_plan_leave_the_reachable_bins() -> None:
    result = kernels.exclude_bins(np.array([True, False, True, True]), [2])
    assert result.dtype == np.bool_
    assert result.tolist() == [True, False, False, True]


@given(
    reachable=st.lists(st.booleans(), max_size=12),
    used=st.lists(st.integers(min_value=0, max_value=15), max_size=3),
)
def test_a_bin_stays_reachable_if_and_only_if_no_change_of_the_plan_moves_to_it(
    reachable: list[bool],
    used: list[int],
) -> None:
    result = kernels.exclude_bins(np.array(reachable, dtype=np.bool_), used).tolist()
    assert result == [is_reachable and bin_index not in used for bin_index, is_reachable in enumerate(reachable)]


def test_the_centred_scores_have_the_mean_of_their_bin_removed() -> None:
    result = kernels.centre_rows(np.array([[1.0, 2.0, 6.0], [0.5, 0.5, 2.0]]))
    assert result.shape == (2, 3)
    assert result.tolist() == [[-2.0, -1.0, 3.0], [-0.5, -0.5, 1.0]]


def test_the_centred_scores_of_an_empty_graph_are_empty() -> None:
    assert kernels.centre_rows(np.empty((0, 3))).shape == (0, 3)


@pytest.mark.parametrize("bad_score", [math.nan, math.inf, -math.inf, 2.0**501])
def test_the_centring_rejects_a_score_outside_its_theorem(bad_score: float) -> None:
    with pytest.raises(UnsupportedModelError, match="at most 2\\^500"):
        kernels.centre_rows(np.array([[1.0, bad_score, 0.0]]))


@given(
    rows=st.lists(
        st.lists(st.floats(min_value=-1e6, max_value=1e6, allow_nan=False), min_size=2, max_size=7),
        min_size=1,
        max_size=4,
    ).filter(lambda rows: len({len(row) for row in rows}) == 1),
)
def test_the_centred_scores_equal_the_numpy_centring_for_fewer_than_eight_classes(rows: list[list[float]]) -> None:
    scores = np.array(rows)
    assert kernels.centre_rows(scores).tolist() == (scores - scores.mean(axis=1, keepdims=True)).tolist()


@given(
    scores=st.lists(st.floats(min_value=-1e9, max_value=1e9, allow_nan=False), min_size=2, max_size=30),
)
def test_the_difference_of_two_centred_scores_is_within_the_bound_of_the_proof(scores: list[float]) -> None:
    centred = kernels.centre_rows(np.array([scores]))[0]
    total = 0.0
    for score in scores:  # the order of the kernel: from the first class to the last
        total += score
    mean = Fraction(total / len(scores))
    for (first, first_score), (second, second_score) in itertools.combinations(enumerate(scores), 2):
        exact = Fraction(first_score) - Fraction(second_score)
        error = abs(Fraction(centred[first]) - Fraction(centred[second]) - exact)
        sizes = abs(Fraction(first_score) - mean) + abs(Fraction(second_score) - mean)
        assert error <= sizes / 2**53 + Fraction(1, 2**1074)


# --- EBAML_UNPROVEN_INPUTS=warn ---


@pytest.fixture
def warn_unproven(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow the kernels that return a certificate to run on a number larger than 2^900."""
    monkeypatch.setenv("EBAML_UNPROVEN_INPUTS", "warn")


@pytest.mark.usefixtures("warn_unproven")
@pytest.mark.parametrize("towards_outcome", [True, False])
def test_the_threshold_search_runs_on_an_offset_out_of_range_with_no_certificate(*, towards_outcome: bool) -> None:
    problem = _problem([_feature([0.0, 1.0], 1)], 2.0**901, towards_outcome=towards_outcome)
    with pytest.warns(UnprovenInputWarning, match="offset of the decision"):
        answer = kernels.threshold_search(problem)
    assert answer.certified is False


@pytest.mark.usefixtures("warn_unproven")
def test_the_threshold_search_runs_on_a_score_out_of_range_with_no_certificate() -> None:
    with pytest.warns(UnprovenInputWarning, match="feature 1 must be finite"):
        answer = kernels.threshold_search(
            _problem([_feature([0.0, -1.0], 0), _feature([2.0**901, 0.0], 0)], 0.5, towards_outcome=True),
        )
    assert answer.certified is False


@pytest.mark.usefixtures("warn_unproven")
def test_the_threshold_search_runs_on_a_deviation_out_of_range_with_no_certificate() -> None:
    problem = _problem([_feature([0.0, 0.0], 0, [2.0**901, 0.0])], 0.0, towards_outcome=True, deviation_weight=1.0)
    with pytest.warns(UnprovenInputWarning, match="feature 0 must be finite"):
        assert kernels.threshold_search(problem).certified is False


@pytest.mark.usefixtures("warn_unproven")
def test_the_threshold_search_warns_once_for_each_input_out_of_range() -> None:
    problem = _problem([_feature([2.0**901, 0.0], 0), _feature([0.0, 2.0**902], 0)], 2.0**903, towards_outcome=True)
    with pytest.warns(UnprovenInputWarning) as recorded:
        kernels.threshold_search(problem)
    assert len(recorded) == 3


@pytest.mark.usefixtures("warn_unproven")
def test_the_threshold_search_inside_the_range_keeps_its_certificate_and_warns_of_nothing(
    recwarn: pytest.WarningsRecorder,
) -> None:
    answer = kernels.threshold_search(_problem([_feature([0.0, -1.0], 0)], -5.0, towards_outcome=True))
    assert answer.certified is True
    assert len(recwarn) == 0


@pytest.mark.usefixtures("warn_unproven")
def test_the_threshold_search_with_the_certificate_off_keeps_it_off_in_the_warn_mode() -> None:
    answer = kernels.threshold_search(_problem([_feature([0.0, 1.0], 1)], 0.0, towards_outcome=True))
    assert (answer.count, answer.certified) == (1, False)


@pytest.mark.usefixtures("warn_unproven")
@pytest.mark.parametrize("offset", [math.inf, -math.inf, math.nan])
def test_the_warn_mode_still_rejects_an_offset_that_is_not_finite(offset: float) -> None:
    with pytest.raises(UnsupportedModelError, match="offset"):
        kernels.threshold_search(_problem([_feature([0.0], 0)], offset, towards_outcome=True))


@pytest.mark.usefixtures("warn_unproven")
@pytest.mark.parametrize("score", [math.inf, math.nan])
def test_the_warn_mode_still_rejects_a_score_that_is_not_finite(score: float) -> None:
    with pytest.raises(UnsupportedModelError, match="finite"):
        kernels.threshold_search(_problem([_feature([score, 0.0], 0)], 0.0, towards_outcome=True))


@pytest.mark.usefixtures("warn_unproven")
@pytest.mark.parametrize("deviation_weight", [-1.0, math.inf, math.nan])
def test_the_warn_mode_still_rejects_a_number_of_deviations_out_of_range(deviation_weight: float) -> None:
    with pytest.raises(OptionRangeError, match="standard deviations"):
        kernels.threshold_search(
            _problem([_feature([0.0], 0)], 0.0, towards_outcome=True, deviation_weight=deviation_weight),
        )


@pytest.mark.usefixtures("warn_unproven")
@pytest.mark.parametrize(
    ("feature", "message"),
    [
        (kernels.ThresholdFeature(np.zeros(2), np.zeros(3), np.ones(2, dtype=np.bool_), 0), "one deviation"),
        (_feature([0.0, 0.0], 0, [-1.0, 0.0]), "not be negative"),
        (kernels.ThresholdFeature(np.zeros(2), np.zeros(2), np.array([False, True]), 0), "allowed bin"),
    ],
)
def test_the_warn_mode_still_rejects_a_feature_with_a_wrong_shape(
    feature: kernels.ThresholdFeature,
    message: str,
) -> None:
    with pytest.raises(UnsupportedModelError, match=message):
        kernels.threshold_search(_problem([feature], 0.0, towards_outcome=True))


@pytest.mark.usefixtures("warn_unproven")
@pytest.mark.parametrize("towards_outcome", [True, False])
def test_the_gain_kernels_have_no_certificate_so_the_warn_mode_still_rejects_a_number_out_of_range(
    *,
    towards_outcome: bool,
) -> None:
    feature = _feature([2.0**901, 0.0], 0)
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        kernels.gain_table(kernels.GainProblem(features=[feature], sign=1, deviation_weight=0.0, offset=0.0))
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        kernels.alternative_gains(
            kernels.AlternativeProblem(
                features=[feature],
                sign=1,
                deviation_weight=0.0,
                offset=0.0,
                towards_outcome=towards_outcome,
            ),
        )


@pytest.mark.usefixtures("warn_unproven")
def test_the_check_of_a_cover_runs_on_a_gain_out_of_range_with_no_certificate() -> None:
    with pytest.warns(UnprovenInputWarning, match="covering problem"):
        check = kernels.cover_check(np.array([-1.0]), np.array([[2.0**901]]), [0])
    assert check.certified is False


@pytest.mark.usefixtures("warn_unproven")
def test_the_check_of_a_cover_runs_on_a_worst_case_out_of_range_with_no_certificate() -> None:
    with pytest.warns(UnprovenInputWarning, match="covering problem"):
        check = kernels.cover_check(np.array([-(2.0**901)]), np.array([[1.0]]), [0])
    assert check.certified is False


@pytest.mark.usefixtures("warn_unproven")
def test_the_check_of_a_cover_inside_the_range_keeps_its_certificate_and_warns_of_nothing(
    recwarn: pytest.WarningsRecorder,
) -> None:
    check = kernels.cover_check(np.array([-1.0, -2.0]), np.array([[2.0, 0.5], [0.25, 3.0]]), [1, 0])
    assert check == kernels.CoverCheck([1.25, 1.5], sufficient=True, certified=True)
    assert len(recwarn) == 0


@pytest.mark.usefixtures("warn_unproven")
@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_the_warn_mode_still_rejects_a_cover_number_that_is_not_finite(bad: float) -> None:
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        kernels.cover_check(np.array([-1.0]), np.array([[bad]]), [0])
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        kernels.cover_check(np.array([bad]), np.array([[1.0]]), [0])


@pytest.mark.usefixtures("warn_unproven")
def test_the_kernels_without_a_certificate_reject_a_number_out_of_range_in_the_warn_mode() -> None:
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        kernels.prune_cover(np.array([-1.0]), np.array([[2.0**901]]), [0])
    with pytest.raises(UnsupportedModelError, match="2\\^500"):
        kernels.cost_bound(2.0**501, 1.0)


def test_the_default_mode_rejects_what_the_warn_mode_allows(recwarn: pytest.WarningsRecorder) -> None:
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        kernels.cover_check(np.array([-1.0]), np.array([[2.0**901]]), [0])
    with pytest.raises(UnsupportedModelError, match="offset"):
        kernels.threshold_search(_problem([_feature([0.0], 0)], 2.0**901, towards_outcome=True))
    assert len(recwarn) == 0
