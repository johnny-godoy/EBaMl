"""The outer bags of an EBM as samples of a new fit, for a plan that each of them must accept.

A confidence level moves each score on its own. A new fit moves the scores together: the bins of a feature are fitted on
the same rows, so an error of one of them shows in the others too. The outer bags of the EBM keep these joint moves,
because each bag is a whole model.

A bag leaves out 15 % of the rows only, so the bags are closer to each other than two new fits are. The factor
``REFIT_SPREAD`` widens the distance of each bag from the model to that of a new sample of rows. A plan that every
widened bag accepts is an estimate that the plan outlives a new fit. It promises nothing about one.
"""

import typing
from collections.abc import Sequence

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.core.custom_types import ExplainableBoostingModel
from ebaml.core.exceptions import UnsupportedModelError
from ebaml.graphs.terms import main_term
from ebaml.local.fact_features import Feature
from ebaml.local.plan_ties import REFIT_SPREAD


@attrs.frozen
class RefitBag:
    """One outer bag, with its distance from the model widened to that of a new fit.

    Attributes
    ----------
    scores: list[npt.NDArray[np.float64]]
        For each feature, the score of each bin of its graph, with one column for each class of a multiclass model.
    intercepts: list[float]
        The intercept of each output.

    """

    scores: list[npt.NDArray[np.float64]]
    intercepts: list[float]

    def views(self, features: Sequence[Feature], columns: tuple[int, int] | None) -> list[Feature]:
        """Give the features the scores of the bag, as one margin sees them.

        Parameters
        ----------
        features: Sequence[Feature]
            The features, with the bins that a plan can reach.
        columns: tuple[int, int] | None
            The two outputs that the margin compares (``Feature.against``).

        Returns
        -------
        list[Feature]
            The same features. The deviations are zero, because a bag is one model and not a spread of models.

        """
        return [
            attrs.evolve(
                feature,
                graph=attrs.evolve(feature.graph, scores=scores, stds=np.zeros_like(scores)),
                columns=columns,
            )
            for feature, scores in zip(features, self.scores, strict=True)
        ]


def _widened(
    fitted: npt.NDArray[np.float64],
    bags: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Move each bag away from the model by ``REFIT_SPREAD`` times its distance from the mean of the bags.

    Returns
    -------
    npt.NDArray[np.float64]
        The numbers of each bag. Their mean is the number of the model.

    """
    moved: npt.NDArray[np.float64] = fitted + REFIT_SPREAD * (bags - bags.mean(axis=0))
    return moved


def read_refit_bags(ebm: ExplainableBoostingModel, features: Sequence[Feature]) -> list[RefitBag]:
    """Read the outer bags of a model with no pair term.

    Parameters
    ----------
    ebm: ExplainableBoostingModel
        The fitted EBM.
    features: Sequence[Feature]
        The features of the instance, in the order of the model.

    Returns
    -------
    list[RefitBag]
        One entry for each outer bag.

    Raises
    ------
    UnsupportedModelError
        If the model has fewer than two outer bags, or keeps no score for them.

    """
    terms = [main_term(ebm, index) for index, _ in enumerate(features)]
    stored = [ebm.bagged_intercept_, *(ebm.bagged_scores_[term] for term in terms)]
    # a model can hold no scores of its bags
    if any(values is None or len(values) < 2 for values in stored):  # ruff: ignore[magic-value-comparison] -- one bag has no spread
        msg = (
            "accepted_by_bags needs a model with at least two outer bags. Fit the EBM with outer_bags=2 or more, or "
            "leave the option off."
        )
        raise UnsupportedModelError(msg)
    intercepts, *bags = [np.asarray(values, dtype=float) for values in stored]
    fitted = [np.asarray(ebm.term_scores_[term], dtype=float) for term in terms]
    # the first and the last bin of a term hold the missing and the unknown values, which no graph shows
    scores = [_widened(term, term_bags)[:, 1:-1] for term, term_bags in zip(fitted, bags, strict=True)]
    totals = _widened(np.ravel(ebm.intercept_).astype(float), intercepts.reshape(len(intercepts), -1))
    rows = typing.cast("list[list[float]]", totals.tolist())
    return [
        RefitBag([feature_scores[position] for feature_scores in scores], total) for position, total in enumerate(rows)
    ]
