"""The structure of the terms of a fitted EBM: main effects only, or main effects and pair terms.

The structure decides which algorithms apply to a model. Without pair terms, the effects of the features add up one
feature at a time, and the exact greedy algorithms of the local explanations hold. A pair term adds an effect of two
features together, so those algorithms do not apply. Each structure is one class, and ``model_structure`` reads the
structure where a model enters ``ebaml``. Other code then asks the structure for its path, and does not test the length
of a term again.

EBaMl supports terms of one and two features. ``model_structure`` raises ``UnsupportedModelError`` for a term of three
or more features, with the steps to fix the model.
"""

import abc
from typing import override

import attrs
import numpy as np

from ebaml.core.custom_types import ExplainableBoostingModel
from ebaml.core.exceptions import UnsupportedModelError

_PAIR = 2


@attrs.frozen
class ModelStructure(abc.ABC):
    """The structure of the terms of an EBM.

    Attributes
    ----------
    zero_pair_terms: tuple[str, ...]
        The names of the pair terms whose scores are all zero, in the order of the model. Such a term changes no
        prediction, so it does not make the model pairwise. The results that read the structure name these terms, so
        that no part of the model is left out in silence.

    """

    zero_pair_terms: tuple[str, ...] = attrs.field(converter=tuple)

    @abc.abstractmethod
    def require_additive(self, use: str) -> None:
        """Check that the effects of the features add up one feature at a time.

        Parameters
        ----------
        use: str
            The name of the feature that needs the check, as the subject of the error message. For example,
            ``"Local explanations"``.

        Raises
        ------
        UnsupportedModelError
            If the model has a pair term with a score other than zero.

        """

    @abc.abstractmethod
    def scored_pair_terms(self) -> tuple[str, ...]:
        """Name the pair terms with a score other than zero, which change the predictions.

        Returns
        -------
        tuple[str, ...]
            The names, in the order of the model. Empty for an additive model.

        """


@attrs.frozen
class Additive(ModelStructure):
    """An EBM whose terms with a score other than zero are main effects only.

    Examples
    --------
    >>> Additive(zero_pair_terms=()).require_additive("Local explanations")

    """

    @override
    def require_additive(self, use: str) -> None:
        return

    @override
    def scored_pair_terms(self) -> tuple[str, ...]:
        return ()


@attrs.frozen
class Pairwise(ModelStructure):
    """An EBM with at least one pair term that has a score other than zero.

    Attributes
    ----------
    pair_terms: tuple[str, ...]
        The names of the pair terms with a score other than zero, in the order of the model.

    Examples
    --------
    >>> structure = Pairwise(zero_pair_terms=(), pair_terms=("age & sex",))
    >>> structure.require_additive("Local explanations")
    Traceback (most recent call last):
    ...
    ebaml.core.exceptions.UnsupportedModelError: Local explanations need an EBM without interactions. ...

    """

    pair_terms: tuple[str, ...] = attrs.field(converter=tuple, kw_only=True)

    @override
    def require_additive(self, use: str) -> None:
        names = list(self.pair_terms)
        msg = (
            f"{use} need an EBM without interactions. The model has the pair terms {names}. Fit the model with"
            f" interactions=0, or remove the pair terms with RemoveTerms({names}) in an EditSession."
        )
        raise UnsupportedModelError(msg)

    @override
    def scored_pair_terms(self) -> tuple[str, ...]:
        return self.pair_terms


def model_structure(ebm: ExplainableBoostingModel) -> ModelStructure:
    """Read the structure of the terms of a fitted EBM.

    A model without pair terms is ``Additive``, and the function reads ``term_features_`` only, never the scores. A
    model with pair terms is ``Pairwise`` if one of them has a score other than zero, and ``Additive`` otherwise. Both
    name the pair terms whose scores are all zero.

    Parameters
    ----------
    ebm: ExplainableBoostingModel
        The fitted EBM.

    Returns
    -------
    ModelStructure
        ``Additive`` or ``Pairwise``.

    Raises
    ------
    UnsupportedModelError
        If a term has three or more features.

    Examples
    --------
    >>> import numpy as np
    >>> from interpret.glassbox import ExplainableBoostingRegressor
    >>> from ebaml import model_structure
    >>> random_generator = np.random.default_rng(0)
    >>> inputs = random_generator.normal(size=(200, 2))
    >>> ebm = ExplainableBoostingRegressor(interactions=0, outer_bags=2).fit(inputs, inputs[:, 0])
    >>> type(model_structure(ebm)).__name__
    'Additive'

    """
    # the sizes come from term_features_ alone, so a model without pair terms reads no other attribute
    sizes = [len(features) for features in ebm.term_features_]
    large = [ebm.term_names_[term_index] for term_index, size in enumerate(sizes) if size > _PAIR]
    if large:
        msg = (
            f"EBaMl supports terms of one or two features. The terms {large} have three or more. Fit the model with"
            " pairs only, with interactions=N or a list of pairs such as interactions=[(0, 1)], or remove the terms"
            f" before you pass the model to EBaMl: ebm.remove_terms({large})."
        )
        raise UnsupportedModelError(msg)
    pairs = [term_index for term_index, size in enumerate(sizes) if size == _PAIR]
    if not pairs:
        return Additive(zero_pair_terms=())
    zero = [ebm.term_names_[term_index] for term_index in pairs if not np.any(ebm.term_scores_[term_index])]
    nonzero = [ebm.term_names_[term_index] for term_index in pairs if np.any(ebm.term_scores_[term_index])]
    if not nonzero:
        return Additive(zero_pair_terms=zero)
    return Pairwise(zero_pair_terms=zero, pair_terms=nonzero)
