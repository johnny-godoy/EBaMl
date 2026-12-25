"""The sufficient reason of a prediction: the features that fix the decision whatever the other inputs are."""

import operator
from collections.abc import Callable, Sequence

import attrs

from ebaml.core import kernels
from ebaml.local.covering_problem import CoveringProblem
from ebaml.local.covering_solvers import CoveringSolver
from ebaml.local.fact_features import Feature, robust_scores
from ebaml.local.fact_types import LocalOptions, SufficientReason
from ebaml.local.minimality import MinimalityStatus


@attrs.frozen
class _Gain:
    """What knowing the value of one feature guarantees."""

    gain: float
    feature: Feature


def fixing_order(features: Sequence[Feature], sign: int, deviation_weight: float) -> list[_Gain]:
    """Features by how much knowing their value guarantees, largest first.

    Parameters
    ----------
    features : Sequence[Feature]
        The features.
    sign : int
        ``1`` if the outcome is the positive class, ``-1`` otherwise.
    deviation_weight : float
        Standard deviations to move the scores by.

    Returns
    -------
    list[_Gain]
        The guaranteed gain and the feature, largest gain first.

    """
    gains = []
    for feature in features:
        guaranteed = robust_scores(feature, sign, deviation_weight, towards_outcome=True)
        gains.append(_Gain(float(guaranteed[feature.bin_index] - guaranteed.min()), feature))
    return sorted(gains, key=operator.attrgetter("gain"), reverse=True)


def _sufficient_reason(
    features: Sequence[Feature],
    intercept: float,
    sign: int,
    deviation_weight: float,
) -> SufficientReason | None:
    """Minimum sufficient reason: fix the features that guarantee the most until no completion can flip the outcome.

    Parameters
    ----------
    features : Sequence[Feature]
        The features.
    intercept : float
        The intercept of the model, moved by the threshold of the decision (zero for a classifier).
    sign : int
        ``1`` if the decision says that the score is high, ``-1`` if it says that the score is low.
    deviation_weight : float
        The number of standard deviations that each score moves against the claim.

    Returns
    -------
    SufficientReason | None
        The features to fix, or None if even all of them do not guarantee the outcome.

    Kernel K4 runs the search (``ebaml.core.kernels.threshold_search``). If a tested sum is too close to the threshold
    to decide its side, the reason has the status ``FLOAT_NEAR_TIE`` and the lower bound zero. If an input is outside
    the proved range, the status is ``INPUT_OUTSIDE_PROVED_RANGE`` and the lower bound zero.

    """
    answer = kernels.threshold_search(
        kernels.ThresholdProblem(
            features=[kernels.ThresholdFeature(f.scores, f.stds, f.plausible, f.bin_index) for f in features],
            sign=sign,
            deviation_weight=deviation_weight,
            offset=intercept,
            towards_outcome=True,
            first=0,
        ),
    )
    if answer.count is None:
        return None
    count = answer.count
    # a certified answer in the proved range is the minimum, as rust_sufficient proves; otherwise no bound but the
    # trivial one holds
    minimality = MinimalityStatus.of_kernel(
        certified=answer.certified,
        in_proved_range=answer.in_proved_range,
        proved=MinimalityStatus.SORTING_PROOF,
    )
    return SufficientReason(
        features=[features[index].name for index in answer.order[:count]],
        guaranteed_margin=answer.total,
        minimality=minimality,
        lower_bound=count if minimality.is_optimal else 0,
    )


@attrs.frozen
class Bound:
    """One margin of the decision: ``sign * (intercept + the scores)`` is positive while the margin holds.

    ``columns`` names the two outputs that a margin of a multiclass classifier compares, and ``None`` otherwise.
    """

    intercept: float
    sign: int
    columns: tuple[int, int] | None = None


@attrs.frozen
class GainTable:
    """The numbers of the covering problem of a decision with several margins."""

    worst: list[float]
    gains: list[list[float]]


def gain_table(features: Sequence[Feature], bounds: Sequence[Bound], deviation_weight: float) -> GainTable:
    """Read, for each margin, its worst case and how much each feature raises it when fixed.

    Kernel K6 computes the numbers of each margin (``ebaml.core.kernels.gain_table``). The paper of the local
    explanations bounds the error of each gain and of each worst case (``rust_gain_table_error``).

    Parameters
    ----------
    features : Sequence[Feature]
        The features.
    bounds : Sequence[Bound]
        The margins of the decision.
    deviation_weight : float
        Standard deviations to move the scores by.

    Returns
    -------
    GainTable
        The worst cases and the gains.

    """
    worst: list[float] = []
    gains: list[list[float]] = []
    for bound in bounds:
        views = [feature.against(bound.columns) for feature in features]
        margin = kernels.gain_table(
            kernels.GainProblem(
                features=[
                    kernels.ThresholdFeature(view.scores, view.stds, view.plausible, view.bin_index) for view in views
                ],
                sign=bound.sign,
                deviation_weight=deviation_weight,
                offset=bound.intercept,
            ),
        )
        worst.append(margin.worst)
        gains.append(margin.gains)
    return GainTable(worst, gains)


def _several_margins_reason(
    features: Sequence[Feature],
    table: GainTable,
    search: CoveringSolver,
    seed: int,
) -> SufficientReason | None:
    """Choose a sufficient reason for a decision with several margins, with the search of the user.

    Each feature is a group with one alternative: the feature keeps its value.

    Parameters
    ----------
    features : Sequence[Feature]
        The features.
    table : GainTable
        The worst cases and the gains.
    search : CoveringSolver
        How to choose the features.
    seed : int
        The seed of the solver.

    Returns
    -------
    SufficientReason | None
        The reason, or None if even all the features do not guarantee the decision.

    """
    groups = [
        [[margin_gains[index] for margin_gains in table.gains]]
        # nosemgrep: ebaml-no-range-len -- the index addresses the feature in the gains of every margin
        for index in range(len(features))
    ]
    cover = search.solve(CoveringProblem(table.worst, groups), seed=seed)
    if cover is None:
        return None
    return SufficientReason(
        features=[features[choice.group].name for choice in cover.choices],
        guaranteed_margin=cover.guaranteed_margin,
        minimality=cover.minimality,
        lower_bound=cover.lower_bound,
    )


def find_reason(
    features: Sequence[Feature],
    bounds: Sequence[Bound],
    deviation_weight: float,
    options: LocalOptions,
) -> SufficientReason | None:
    """Choose the sufficient reason of a decision.

    One margin has a smallest set that sorting finds exactly. Several margins use the search of the user.

    Parameters
    ----------
    features : Sequence[Feature]
        The features.
    bounds : Sequence[Bound]
        The margins of the decision.
    deviation_weight : float
        Standard deviations to move the scores by.
    options : LocalOptions
        Uses ``search`` and ``seed`` when the decision has several margins.

    Returns
    -------
    SufficientReason | None
        The reason, or None if even all the features do not guarantee the decision.

    """
    if len(bounds) == 1:
        views = [f.against(bounds[0].columns) for f in features]
        return _sufficient_reason(views, bounds[0].intercept, bounds[0].sign, deviation_weight)
    return _several_margins_reason(
        features,
        gain_table(features, bounds, deviation_weight),
        options.search,
        options.seed,
    )


@attrs.frozen
class SearchedReasons:
    """The sufficient reason at the asked confidence, and the one of the fitted model when the first does not exist.

    Attributes
    ----------
    robust: SufficientReason | None
        The reason at the asked confidence, or ``None`` if no set holds there.
    fitted: SufficientReason | None
        The reason with the fitted scores. It is ``None`` when ``robust`` exists, when the search already asked for
        the fitted scores, and when no set holds with them.

    """

    robust: SufficientReason | None
    fitted: SufficientReason | None


def search_reasons(find: Callable[[float], SufficientReason | None], deviation_weight: float) -> SearchedReasons:
    """Search for a sufficient reason, and search again with the fitted scores if no set holds at the confidence.

    The two results stay apart, because the second one is weaker: the uncertainty of the scores can break it.

    Parameters
    ----------
    find: Callable[[float], SufficientReason | None]
        Finds the reason when each score moves by a number of standard deviations.
    deviation_weight: float
        The number of standard deviations of the asked confidence.

    Returns
    -------
    SearchedReasons
        The two results.

    """
    robust = find(deviation_weight)
    fitted = find(0.0) if robust is None and deviation_weight > 0 else None
    return SearchedReasons(robust, fitted)
