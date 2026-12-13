"""The bins of one set of rows, shared by the classifiers that bin the rows alike.

``edit_effect`` scores the same rows with the original, the last and the current model of a session. Most edits change
the scores of a model and keep its bins, and the binning takes about two thirds of the time of ``decision_function``.
So the models with equal bins share one binning of the rows.
"""

from typing import cast

import attrs
import numpy as np
import numpy.typing as npt
from interpret.glassbox._ebm._bin import eval_terms  # ruff: ignore[import-private-name] -- decision_function bins the rows with it, and interpret has no public call that returns the bins
from interpret.utils._clean_simple import clean_X_and_init_score  # ruff: ignore[import-private-name] -- decision_function cleans the rows with it before eval_terms, and interpret has no public form

from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.core.json_codec import to_json


def _binning_key(classifier: ExplainableBoostingClassifier) -> bytes:
    """Write every attribute of a classifier that its binning of the rows reads.

    Equal bytes give equal bins. The JSON of a float is the shortest text that reads back as the same float, so a
    difference in the bytes is a difference of the values, or of the order of the categories of a feature. Two
    classifiers that differ only in that order bin alike but do not share a binning, which costs time and no accuracy.

    Parameters
    ----------
    classifier : ExplainableBoostingClassifier
        The classifier.

    Returns
    -------
    bytes
        The names and types of the features, the bins and the features of each term.

    """
    return to_json(
        [
            list(classifier.feature_names_in_),
            list(classifier.feature_types_in_),
            classifier.bins_,
            classifier.term_features_,
        ],
    )


# the bins of one term for each row: one array for a main effect, one array for each feature of an interaction
type _TermBins = npt.NDArray[np.integer] | tuple[npt.NDArray[np.integer], ...]


@attrs.frozen(eq=False)
class _Binning:
    """The bins of each term for each row, for the classifiers whose binning attributes write ``key``."""

    key: bytes
    row_count: int
    term_bins: list[_TermBins]


@attrs.define(eq=False)
class RowBins:
    """One set of rows, with the binning of each distinct set of bins that scored them.

    Attributes
    ----------
    rows: npt.ArrayLike
        The rows, as the frame of the caller, with the columns in the order of the models.

    """

    rows: npt.ArrayLike
    _binnings: list[_Binning] = attrs.field(factory=list, init=False)

    def classifier_scores(self, classifier: ExplainableBoostingClassifier) -> npt.NDArray[np.float64]:
        """Give the scores of a classifier for each row, as ``decision_function`` gives them.

        The sum runs in the order of ``decision_function``: the intercept, then the score of each term. So each score
        is equal to the score of ``decision_function``, bit for bit.

        Parameters
        ----------
        classifier : ExplainableBoostingClassifier
            The classifier. It has the features of the rows.

        Returns
        -------
        npt.NDArray[np.float64]
            One score for each row of a binary classifier, and one for each class of a multiclass classifier.

        """
        binning = self._binning(classifier)
        intercept = np.asarray(classifier.intercept_, dtype=np.float64)
        shape = binning.row_count if intercept.size == 1 else (binning.row_count, intercept.size)
        scores = np.full(shape, intercept, dtype=np.float64)
        if binning.row_count == 0:
            # interpret adds no term score to an empty set of rows, so the binning has no term
            return scores
        for term_scores, bins in zip(classifier.term_scores_, binning.term_bins, strict=True):
            scores += term_scores[bins]
        return scores

    def _binning(self, classifier: ExplainableBoostingClassifier) -> _Binning:
        key = _binning_key(classifier)
        for binning in self._binnings:
            if binning.key == key:
                return binning
        rows, row_count, _ = cast(
            tuple[npt.NDArray[np.generic], int, None],
            clean_X_and_init_score(
                self.rows,
                None,
                classifier.feature_names_in_,
                classifier.feature_types_in_,
                classifier.link_,
                classifier.link_param_,
            ),
        )
        term_bins = (
            cast(
                list[_TermBins],
                list(
                    eval_terms(
                        rows,
                        row_count,
                        classifier.feature_names_in_,
                        classifier.feature_types_in_,
                        classifier.bins_,
                        classifier.term_features_,
                    ),
                ),
            )
            # interpret bins no term of an empty set of rows
            if row_count > 0
            else []
        )
        binning = _Binning(key, row_count, term_bins)
        self._binnings.append(binning)
        return binning
