"""The completions of a partially known instance of a model with pair terms: the order of the reveals, and the shares.

The share of completions follows the assumptions of ``ebaml.local.completions``: the unknown features are independent,
each one takes a bin with the share of the training weight of the bin, and the scores are the fitted ones. A bin of the
main effect can hold several atoms (``ebaml.local.pair_model``). The model keeps no weight for an atom, so each atom
of a bin has the same chance. Both are estimates, and a seed makes them reproducible.
"""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from ebaml.local.counterfactuals import Totals
from ebaml.local.decisions import Margin
from ebaml.local.fact_types import CompletionStep, LocalOptions
from ebaml.local.pair_model import MarginTerms, PairwiseModel
from ebaml.local.pair_reasons import worst_completion
from ebaml.local.pair_search import PairSearch


def reveal_pair_order(
    model: PairwiseModel,
    terms: Sequence[MarginTerms],
    search: PairSearch,
    deviation_weight: float,
) -> list[int]:
    """Order the features by how much knowing the value of one of them guarantees, largest first.

    The gain of a feature is the rise of the lowest margin when the feature alone is fixed at the instance. A feature
    ranks by its smallest gain over the margins, because a feature that helps one margin and not another is no help for
    the decision. The order is stable, so the features of equal gain keep their order in the model.

    Parameters
    ----------
    model: PairwiseModel
        The model.
    terms: Sequence[MarginTerms]
        The numbers of each margin of the decision.
    search: PairSearch
        The solver of the worst completion.
    deviation_weight: float
        The number of deviations that each score moves against the decision.

    Returns
    -------
    list[int]
        The positions of the features, in the order that the steps reveal them.

    """
    nothing = [worst_completion(model, term, set(), search, deviation_weight).value for term in terms]
    gains = []
    for index, _ in enumerate(model.features):
        fixed = [worst_completion(model, term, {index}, search, deviation_weight).value for term in terms]
        gains.append(min(value - base for value, base in zip(fixed, nothing, strict=True)))
    return [index for index, _ in sorted(enumerate(gains), key=lambda item: -item[1])]


def _sample_atoms(model: PairwiseModel, options: LocalOptions) -> list[npt.NDArray[np.intp]]:
    """Draw an atom of each feature for each sample: a bin by its training weight, then an atom of the bin.

    Returns
    -------
    list[npt.NDArray[np.intp]]
        The sampled atoms of each feature, in the order of the features.

    """
    random_generator = np.random.default_rng(options.seed)
    sampled = []
    for feature, atoms in zip(model.features, model.atoms, strict=True):
        weights = np.asarray(feature.weights, dtype=float)
        bins = random_generator.choice(len(weights), size=options.n_samples, p=weights / weights.sum())
        inside = random_generator.random(options.n_samples)
        first = np.searchsorted(atoms.main_bins, bins, side="left")
        count = np.searchsorted(atoms.main_bins, bins, side="right") - first
        sampled.append((first + np.minimum((inside * count).astype(np.intp), count - 1)).astype(np.intp))
    return sampled


def sample_pair_completions(
    model: PairwiseModel,
    order: Sequence[int],
    margins: tuple[Margin, ...],
    totals: Totals,
    options: LocalOptions,
) -> list[CompletionStep]:
    """Count completions, estimated by sampling the unknown features from their training bin weights.

    Parameters
    ----------
    model: PairwiseModel
        The model.
    order: Sequence[int]
        The features in the order they are revealed.
    margins: tuple[Margin, ...]
        The margins of the decision. A sample keeps the decision if every margin holds.
    totals: Totals
        The intercepts of the model.
    options: LocalOptions
        Uses ``n_samples``, ``seed`` and ``max_steps``.

    Returns
    -------
    list[CompletionStep]
        One step for each count of revealed features, from none up to ``max_steps``. A step holds the share of samples
        that keep the decision.

    """
    draws = _sample_atoms(model, options)
    instance = model.instance
    steps = []
    for step in range(min(options.max_steps, len(order)) + 1):
        known = set(order[:step])
        atoms = [
            np.full(options.n_samples, instance[index], dtype=np.intp) if index in known else draws[index]
            for index, _ in enumerate(model.features)
        ]
        holds = np.ones(options.n_samples, dtype=bool)
        for margin in margins:
            terms = model.terms(margin.offset(totals.intercepts), 1, margin.columns)
            total = terms.offset
            for index, feature_atoms in enumerate(model.atoms):
                total += terms.main[index][feature_atoms.main_bins[atoms[index]]]
            for position, table in enumerate(model.tables):
                total += terms.cells[position][
                    table.first_bins[atoms[table.first]],
                    table.second_bins[atoms[table.second]],
                ]
            holds &= (total > 0) == (margin.sign == 1)
        steps.append(CompletionStep([model.features[index].name for index in order[:step]], float(np.mean(holds))))
    return steps
