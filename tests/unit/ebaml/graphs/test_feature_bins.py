"""Tests for the bins of a feature in a term."""

import numpy as np
import pytest

from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.core.exceptions import InvalidOptionError
from ebaml.graphs.feature_bins import feature_bins
from tests.unit.ebaml.conftest import fake_model

INF = float("inf")


def binned_model() -> ExplainableBoostingClassifier:
    return fake_model(
        feature_names_in_=["age", "color", "weight"],
        feature_types_in_=["continuous", "nominal", "continuous"],
        # the main effect of age reads the first level, a pair term the second; weight has one level only
        bins_=[
            [np.array([1.0, 2.0]), np.array([1.5])],
            [{"red": 2, "blue": 1}],
            [np.array([10.0])],
        ],
        feature_bounds_=[(0.0, 3.0), (np.nan, np.nan), (5.0, 15.0)],
    )


@pytest.mark.parametrize(
    ("term_size", "expected"),
    [(1, [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]), (2, [(0.0, 1.5), (1.5, 3.0)])],
)
def test_a_term_reads_the_level_of_cuts_of_its_size(term_size: int, expected: list[tuple[float, float]]) -> None:
    assert feature_bins(binned_model(), 0, term_size=term_size, use_feature_bounds=True) == expected


def test_a_term_larger_than_the_levels_reads_the_last_level() -> None:
    assert feature_bins(binned_model(), 2, term_size=2, use_feature_bounds=True) == [(5.0, 10.0), (10.0, 15.0)]


def test_without_feature_bounds_the_ends_are_infinite() -> None:
    assert feature_bins(binned_model(), 0, term_size=2, use_feature_bounds=False) == [(-INF, 1.5), (1.5, INF)]


@pytest.mark.parametrize("term_size", [1, 2])
def test_a_nominal_feature_lists_its_categories_in_the_order_of_the_scores(term_size: int) -> None:
    assert feature_bins(binned_model(), 1, term_size=term_size, use_feature_bounds=True) == ["blue", "red"]


@pytest.mark.parametrize("feature_type", ["boolean", "interaction"])
def test_a_feature_of_another_type_is_rejected(feature_type: str) -> None:
    model = binned_model()
    model.feature_types_in_ = [feature_type, "nominal", "continuous"]
    with pytest.raises(InvalidOptionError, match=feature_type):
        feature_bins(model, 0, term_size=1, use_feature_bounds=True)
