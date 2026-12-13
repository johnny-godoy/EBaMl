"""The completions of a partially known instance: the order that reveals features, and the share that agree."""

import functools
from collections.abc import Sequence

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.local.fact_features import Feature
from ebaml.local.fact_types import CompletionStep, LocalOptions
from ebaml.local.sufficient_reasons import Bound, fixing_order, gain_table


def sample_completions(
    features: Sequence[Feature],
    order: Sequence[Feature],
    bounds: Sequence[Bound],
    options: LocalOptions,
) -> list[CompletionStep]:
    """Count completions, estimated by sampling the unknown features from their training bin weights.

    The estimate has its own assumptions. The unknown features are independent. Each one takes every bin, also a bin
    that ``min_support`` leaves out of the other two explanations, with the share of the training weight of the bin.
    The scores are the fitted ones, so ``confidence_level`` does not change a share. One generator with the seed of
    the options draws the bins once, and every step uses the same draws. Calls with equal weights, seed and
    number of samples share one draw, so the shares do not change.

    Parameters
    ----------
    features : Sequence[Feature]
        The features.
    order : Sequence[Feature]
        The features in the order they are revealed.
    bounds : Sequence[Bound]
        The margins of the decision. A completion keeps the decision if every margin holds.
    options : LocalOptions
        Uses ``n_samples``, ``seed`` and ``max_steps``.

    Returns
    -------
    list[CompletionStep]
        The share of completions with the same prediction after revealing 0, 1, 2, ... features.

    """
    sampled_bins = _sample_bins(
        options.seed,
        options.n_samples,
        tuple(np.ascontiguousarray(f.weights, dtype=np.float64).tobytes() for f in features),
    )
    # the score of the bin of the instance and of each sampled bin, once for each margin; every step reads them
    draws = [
        [_draw(f.against(bound.columns), bins) for f, bins in zip(features, sampled_bins, strict=True)]
        for bound in bounds
    ]
    steps = []
    for k in range(min(options.max_steps, len(order)) + 1):
        known = {f.name for f in order[:k]}
        holds = np.ones(options.n_samples, dtype=bool)
        for bound, margin_draws in zip(bounds, draws, strict=True):
            # the same additions in the same order at each step, so the shares do not depend on the order of the steps
            total = sum(draw.current if draw.name in known else draw.sampled for draw in margin_draws)
            holds &= (bound.intercept + total > 0) == (bound.sign == 1)
        steps.append(CompletionStep([f.name for f in order[:k]], float(np.mean(holds))))
    return steps


# the explanations of one model draw the same bins for each instance, so keep the draws of a few recent models
_CACHED_DRAWS = 8


@functools.lru_cache(maxsize=_CACHED_DRAWS)
# nosemgrep: ebaml-return-attrs-not-container -- one array of bins for each feature, a homogeneous sequence
def _sample_bins(seed: int, n_samples: int, weight_bytes: tuple[bytes, ...]) -> tuple[npt.NDArray[np.intp], ...]:
    """Draw the bins of each feature from its training bin weights, with one generator in the order of the features.

    The draws depend only on the seed, the number of samples and the weights, so the cache returns the draws of an
    earlier call with equal arguments. The arrays are read-only, because every call that hits the cache shares them.

    Parameters
    ----------
    seed : int
        The seed of the generator.
    n_samples : int
        The number of bins to draw for each feature.
    weight_bytes : tuple[bytes, ...]
        The training bin weights of each feature, as the bytes of a float64 array.

    Returns
    -------
    tuple[npt.NDArray[np.intp], ...]
        The sampled bins of each feature, in the order of the features.

    """
    random_generator = np.random.default_rng(seed)
    sampled_bins = []
    for raw_weights in weight_bytes:
        weights = np.frombuffer(raw_weights, dtype=np.float64)
        bins = random_generator.choice(len(weights), size=n_samples, p=weights / weights.sum())
        bins.setflags(write=False)
        sampled_bins.append(bins)
    return tuple(sampled_bins)


@attrs.frozen
class _Draw:
    """The scores of one feature for one margin: the bin of the instance, and the sampled bins."""

    name: str
    current: float
    sampled: npt.NDArray[np.float64]


def _draw(view: Feature, bins: npt.NDArray[np.intp]) -> _Draw:
    """Read the scores of a feature for one margin.

    Parameters
    ----------
    view : Feature
        The feature as the margin sees it.
    bins : npt.NDArray[np.intp]
        The sampled bins of the feature.

    Returns
    -------
    _Draw
        The score of the bin of the instance, and the score of each sampled bin.

    """
    scores = view.scores
    return _Draw(view.name, float(scores[view.bin_index]), scores[bins])


def _by_smallest_gain(gains: Sequence[Sequence[float]]) -> list[int]:
    """Order the features by the smallest gain over the margins, largest first.

    A feature that helps one margin and does nothing for another one is no help for the claim, so the smallest gain is
    the measure.

    Parameters
    ----------
    gains : Sequence[Sequence[float]]
        For each margin, the gain of each feature.

    Returns
    -------
    list[int]
        The positions of the features.

    """
    feature_count = len(gains[0])
    return sorted(range(feature_count), key=lambda feature: -min(margin_gains[feature] for margin_gains in gains))


def reveal_order(features: Sequence[Feature], bounds: Sequence[Bound], deviation_weight: float) -> list[Feature]:
    """Order the features by how much knowing their value guarantees, largest first.

    Parameters
    ----------
    features : Sequence[Feature]
        The features to order.
    bounds : Sequence[Bound]
        The margins of the decision. A feature ranks by its smallest gain over these margins.
    deviation_weight : float
        The number of standard deviations that each score moves against the claim.

    Returns
    -------
    list[Feature]
        The features in the order that the count-completions steps reveal them.

    """
    if len(bounds) == 1:
        views = [f.against(bounds[0].columns) for f in features]
        by_name = {f.name: f for f in features}
        return [by_name[step.feature.name] for step in fixing_order(views, bounds[0].sign, deviation_weight)]
    return [features[index] for index in _by_smallest_gain(gain_table(features, bounds, deviation_weight).gains)]
