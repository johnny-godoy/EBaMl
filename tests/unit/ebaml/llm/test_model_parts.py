"""Tests for the parts of an EBM that the descriptions cover and leave out."""

from structlog.testing import capture_logs

from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.graphs.model_structure import Additive, Pairwise
from ebaml.llm.model_parts import (
    feature_importances_text,
    features_of_terms,
    features_without_graph,
    omitted_pair_terms,
    pair_terms_of_feature,
)
from tests.unit.ebaml.conftest import fake_model


def test_feature_importances_text() -> None:
    ebm = fake_model(feature_names_in_=["a", "b"], term_features_=[(0,), (1,)], term_importances=lambda: [1.234, 0.5])
    assert feature_importances_text(ebm) == "a: 1.23\nb: 0.50"


def test_feature_importances_text_pairs_each_feature_with_its_own_term() -> None:
    # "a" has no term, so the first importance is that of "b"; the text gave it to "a" and left out "c"
    ebm = fake_model(
        feature_names_in_=["a", "b", "c"],
        term_features_=[(1,), (2,), (1, 2)],
        term_importances=lambda: [1.0, 2.0, 0.5],
    )
    assert feature_importances_text(ebm) == "b: 1.00\nc: 2.00"


def test_feature_importances_text_computes_the_importances_once() -> None:
    calls = []

    def term_importances() -> list[float]:
        calls.append(1)
        return [1.0, 2.0, 3.0]

    ebm = fake_model(
        feature_names_in_=["a", "b", "c"],
        term_features_=[(0,), (1,), (2,)],
        term_importances=term_importances,
    )
    feature_importances_text(ebm)
    assert len(calls) == 1


INTERACTIONS: ExplainableBoostingClassifier = fake_model(
    feature_names_in_=["a", "b", "c"],
    term_names_=["a", "b", "c", "a & b", "b & c"],
    term_features_=[(0,), (1,), (2,), (0, 1), (1, 2)],
)


def test_the_pair_terms_of_a_feature_are_the_given_terms_that_hold_it_in_model_order() -> None:
    every = ["b & c", "a & b"]
    assert pair_terms_of_feature(INTERACTIONS, 0, every) == ["a & b"]
    assert pair_terms_of_feature(INTERACTIONS, 1, every) == ["a & b", "b & c"]
    # a pair term that is not given, such as one whose scores are all zero, is not named
    assert pair_terms_of_feature(INTERACTIONS, 1, ["b & c"]) == ["b & c"]
    assert pair_terms_of_feature(INTERACTIONS, 0, []) == []


def test_the_features_of_terms_are_the_features_that_the_terms_hold() -> None:
    assert features_of_terms(INTERACTIONS, ["b & c"]) == {1, 2}
    assert features_of_terms(INTERACTIONS, ["a", "b & c"]) == {0, 1, 2}
    assert features_of_terms(INTERACTIONS, []) == set()


def test_the_importances_of_the_described_pair_terms_follow_the_features() -> None:
    ebm = fake_model(
        feature_names_in_=["a", "b"],
        term_names_=["a", "b", "a & b"],
        term_features_=[(0,), (1,), (0, 1)],
        term_importances=lambda: [1.0, 2.0, 0.25],
    )
    assert feature_importances_text(ebm, ["a & b"]) == "a: 1.00\nb: 2.00\na & b: 0.25"
    assert feature_importances_text(ebm) == "a: 1.00\nb: 2.00"


def test_the_omitted_pair_terms_are_the_zero_terms_then_the_undescribed_terms_each_with_its_reason() -> None:
    structure = Pairwise(zero_pair_terms=("a & c",), pair_terms=("a & b", "b & c"))
    with capture_logs() as logs:
        assert omitted_pair_terms(structure, describe_pairs=False) == ["a & c", "a & b", "b & c"]
    assert [(log["event"], log["terms"], log["reason"], log["log_level"]) for log in logs] == [
        ("interactions_skipped", ["a & c"], "the scores of the pair terms are all zero", "warning"),
        ("interactions_skipped", ["a & b", "b & c"], "describe_pairs is off", "warning"),
    ]


def test_a_description_of_the_pair_terms_omits_only_the_zero_terms() -> None:
    structure = Pairwise(zero_pair_terms=("a & c",), pair_terms=("a & b",))
    with capture_logs() as logs:
        assert omitted_pair_terms(structure, describe_pairs=True) == ["a & c"]
    assert [log["terms"] for log in logs] == [["a & c"]]


def test_a_model_without_pair_terms_omits_no_term_and_logs_nothing() -> None:
    with capture_logs() as logs:
        assert omitted_pair_terms(Additive(zero_pair_terms=()), describe_pairs=False) == []
    assert logs == []


def test_the_features_without_a_graph_are_the_features_that_are_not_described() -> None:
    with capture_logs() as logs:
        assert features_without_graph(INTERACTIONS, [0, 2]) == ["b"]
    assert [(log["event"], log["features"], log["log_level"]) for log in logs] == [
        ("features_skipped", ["b"], "warning"),
    ]
    assert [log["reason"] for log in logs] == [
        "no described term holds the features",
    ]


def test_a_model_with_a_graph_for_every_feature_logs_nothing() -> None:
    with capture_logs() as logs:
        assert features_without_graph(INTERACTIONS, [0, 1, 2]) == []
    assert logs == []
