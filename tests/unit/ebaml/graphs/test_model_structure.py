"""Tests for the structure of the terms of an EBM."""

import numpy as np
import pytest

import ebaml
from ebaml.core.ebm_classes import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from ebaml.core.exceptions import UnsupportedModelError
from ebaml.graphs.model_structure import Additive, ModelStructure, Pairwise, model_structure
from tests.unit.ebaml.conftest import PARTIAL_KINDS, THREE_FEATURE_TERM, FittedClassifier, PandasFrame, fake_model

type PartialModels = dict[
    tuple[str, str],
    tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, PandasFrame],
]


def test_the_structure_is_public() -> None:
    assert ebaml.model_structure is model_structure
    assert {"Additive", "ModelStructure", "Pairwise", "model_structure"} <= set(ebaml.__all__)


def test_a_model_without_pair_terms_is_additive(continuous_ebm: FittedClassifier) -> None:
    assert model_structure(continuous_ebm[0]) == Additive(zero_pair_terms=())


def test_the_additive_check_reads_the_features_of_the_terms_only() -> None:
    # the model has no scores and no term names, so a read of either fails
    ebm = fake_model(term_features_=[(0,), (1,), (2,)])
    assert model_structure(ebm) == Additive(zero_pair_terms=())


@pytest.mark.parametrize("kind", PARTIAL_KINDS)
def test_a_fitted_pair_term_makes_the_model_pairwise(partial_models: PartialModels, kind: str) -> None:
    ebm, _ = partial_models[kind, "interaction"]
    (pair,) = [name for name, features in zip(ebm.term_names_, ebm.term_features_, strict=True) if len(features) > 1]
    assert model_structure(ebm) == Pairwise(zero_pair_terms=(), pair_terms=(pair,))


@pytest.mark.parametrize("kind", PARTIAL_KINDS)
def test_a_pair_term_with_zero_scores_leaves_the_model_additive_and_is_named(
    zero_pair_models: dict[str, tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, PandasFrame]],
    kind: str,
) -> None:
    ebm, _ = zero_pair_models[kind]
    (pair,) = [name for name, features in zip(ebm.term_names_, ebm.term_features_, strict=True) if len(features) > 1]
    assert model_structure(ebm) == Additive(zero_pair_terms=(pair,))


def test_a_pairwise_model_names_its_zero_and_its_other_pair_terms_in_the_order_of_the_model() -> None:
    ebm = fake_model(
        term_features_=[(0,), (0, 1), (1, 2), (0, 2)],
        term_names_=["a", "a & b", "b & c", "a & c"],
        term_scores_=[np.ones(3), np.zeros((3, 3)), np.full((3, 3), 0.5), np.zeros((3, 3, 2))],
    )
    assert model_structure(ebm) == Pairwise(zero_pair_terms=("a & b", "a & c"), pair_terms=("b & c",))


def test_one_score_other_than_zero_makes_a_pair_term_count() -> None:
    scores = np.zeros((3, 3, 3))
    scores[2, 1, 0] = -1e-12
    ebm = fake_model(term_features_=[(0, 1)], term_names_=["a & b"], term_scores_=[scores])
    assert model_structure(ebm) == Pairwise(zero_pair_terms=(), pair_terms=("a & b",))


def test_a_term_of_three_features_fails_with_its_name_and_the_fix_steps(
    three_feature_model: FittedClassifier,
) -> None:
    with pytest.raises(UnsupportedModelError) as raised:
        model_structure(three_feature_model[0])
    message = str(raised.value)
    assert message.startswith(f"EBaMl supports terms of one or two features. The terms ['{THREE_FEATURE_TERM}'] have")
    assert "interactions=[(0, 1)]" in message
    assert f"ebm.remove_terms(['{THREE_FEATURE_TERM}'])" in message


def test_a_term_of_three_features_fails_before_any_score_is_read() -> None:
    ebm = fake_model(term_features_=[(0,), (0, 1), (0, 1, 2)], term_names_=["a", "a & b", "a & b & c"])
    with pytest.raises(UnsupportedModelError, match=r"\['a & b & c'\]"):
        model_structure(ebm)


def test_an_additive_model_allows_the_additive_algorithms() -> None:
    structure: ModelStructure = Additive(zero_pair_terms=("a & b",))
    structure.require_additive("Local explanations")


def test_a_pairwise_model_refuses_the_additive_algorithms_with_the_fix_steps() -> None:
    structure: ModelStructure = Pairwise(zero_pair_terms=(), pair_terms=("a & b", "b & c"))
    with pytest.raises(UnsupportedModelError) as raised:
        structure.require_additive("Local explanations")
    assert str(raised.value) == (
        "Local explanations need an EBM without interactions. The model has the pair terms ['a & b', 'b & c']. Fit"
        " the model with interactions=0, or remove the pair terms with RemoveTerms(['a & b', 'b & c']) in an"
        " EditSession."
    )


def test_an_additive_model_has_no_scored_pair_term() -> None:
    structure: ModelStructure = Additive(zero_pair_terms=("a & b",))
    assert structure.scored_pair_terms() == ()


def test_a_pairwise_model_names_its_scored_pair_terms_and_not_its_zero_ones() -> None:
    structure: ModelStructure = Pairwise(zero_pair_terms=("a & c",), pair_terms=("a & b", "b & c"))
    assert structure.scored_pair_terms() == ("a & b", "b & c")
