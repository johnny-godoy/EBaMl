"""Name the parts of an EBM that the graph descriptions cover, and the parts that they leave out.

A description of an EBM covers the main effect of each feature, and the pair terms when the caller asks for them. These
functions write the importances of the described terms for the summary, name the pair terms of each feature for the
description of its main effect, and name the pair terms and the features that the descriptions leave out, so that the
prompts can say what the descriptions do not cover (semantic contract 4).
"""

from collections.abc import Collection, Sequence

import structlog

from ebaml.core.custom_types import ExplainableBoostingModel
from ebaml.graphs.model_structure import ModelStructure
from ebaml.graphs.terms import main_effect_features, main_term

logger: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)


def feature_importances_text(ebm: ExplainableBoostingModel, pair_terms: Sequence[str] = ()) -> str:
    """Convert the importances of the main-effect terms and of the described pair terms to text, one line per term.

    Parameters
    ----------
    ebm : ExplainableBoostingModel
        The EBM model.
    pair_terms : Sequence[str], default=()
        The names of the pair terms that the description covers. Their lines follow the lines of the features.

    Returns
    -------
        str: Textual representation of the importances.

    """
    # the importances are kept by term, and term i is not always feature i
    importances = ebm.term_importances()
    feature_lines = [
        f"{ebm.feature_names_in_[feature_idx]}: {importances[main_term(ebm, feature_idx)]:.2f}"
        for feature_idx in main_effect_features(ebm)
    ]
    pair_lines = [f"{name}: {importances[list(ebm.term_names_).index(name)]:.2f}" for name in pair_terms]
    return "\n".join([*feature_lines, *pair_lines])


def pair_terms_of_feature(ebm: ExplainableBoostingModel, feature_index: int, pair_terms: Collection[str]) -> list[str]:
    """Name the pair terms that hold a feature, so that the description of its main effect names them.

    Parameters
    ----------
    ebm : ExplainableBoostingModel
        The EBM.
    feature_index : int
        The index of the feature.
    pair_terms : Collection[str]
        The pair terms to consider: the pair terms with a score other than zero (``ModelStructure.scored_pair_terms``).
        A pair term whose scores are all zero changes no prediction, so the graph of the feature shows all its effect.

    Returns
    -------
    list[str]
        The names of the pair terms that hold the feature, in the order of the model.

    """
    return [
        name
        for name, features in zip(ebm.term_names_, ebm.term_features_, strict=True)
        if name in pair_terms and feature_index in features
    ]


def features_of_terms(ebm: ExplainableBoostingModel, term_names: Collection[str]) -> set[int]:
    """Collect the features of some terms.

    Parameters
    ----------
    ebm : ExplainableBoostingModel
        The EBM.
    term_names : Collection[str]
        The names of the terms.

    Returns
    -------
    set[int]
        The indices of the features of the terms.

    """
    return {
        feature
        for name, features in zip(ebm.term_names_, ebm.term_features_, strict=True)
        if name in term_names
        for feature in features
    }


def omitted_pair_terms(structure: ModelStructure, *, describe_pairs: bool) -> list[str]:
    """Name the pair terms that a description of the model leaves out, and log a warning for each reason.

    The names go to the prompt of the summary, so that its text says what it leaves out. The warnings tell the
    program the same.

    Parameters
    ----------
    structure : ModelStructure
        The structure of the model.
    describe_pairs : bool
        Whether the description covers the pair terms with a score other than zero.

    Returns
    -------
    list[str]
        The pair terms whose scores are all zero, then the pair terms with a score that the description does not cover.

    """
    zero = list(structure.zero_pair_terms)
    undescribed = [] if describe_pairs else list(structure.scored_pair_terms())
    if zero:
        logger.warning("interactions_skipped", terms=zero, reason="the scores of the pair terms are all zero")
    if undescribed:
        logger.warning("interactions_skipped", terms=undescribed, reason="describe_pairs is off")
    return [*zero, *undescribed]


def features_without_graph(ebm: ExplainableBoostingModel, described: Collection[int]) -> list[str]:
    """Name the features that no described term holds, which the descriptions skip, and log a warning.

    Parameters
    ----------
    ebm : ExplainableBoostingModel
        The EBM.
    described : Collection[int]
        The indices of the features that a described term holds: a main effect, or a described pair term.

    Returns
    -------
    list[str]
        The names of the features that ``exclude`` or ``remove_terms`` left without a described term.

    """
    skipped = [name for index, name in enumerate(ebm.feature_names_in_) if index not in described]
    if skipped:
        logger.warning("features_skipped", features=skipped, reason="no described term holds the features")
    return skipped
