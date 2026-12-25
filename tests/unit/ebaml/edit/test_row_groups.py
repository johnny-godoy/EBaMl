"""Tests of the description of a group of rows, against the predictions of the model itself."""

import numpy as np
import pytest

from ebaml.core.ebm_classes import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from ebaml.core.exceptions import InvalidInstanceError
from ebaml.edit.edit_effect import ClassifierMetrics, RegressorMetrics
from ebaml.edit.row_conditions import RowCondition
from ebaml.edit.row_groups import RowGroup, describe_rows
from tests.unit.ebaml.conftest import PandasFrame, as_frame

ADULTS = RowCondition("score", "greater_than", 0.5)


def test_a_group_has_the_counts_and_the_mean_probability_of_each_class(
    edit_ebm: ExplainableBoostingClassifier,
    edit_data: PandasFrame,
) -> None:
    chosen = np.flatnonzero(edit_data["score"].to_numpy() > 0.5)
    group = describe_rows(edit_ebm, as_frame(edit_data), [ADULTS], row_limit=3)
    predicted = np.asarray(edit_ebm.predict(edit_data))[chosen]
    means = np.asarray(edit_ebm.predict_proba(edit_data))[chosen].mean(axis=0)
    assert (group.row_count, group.total_rows) == (len(chosen), len(edit_data))
    assert group.rows == tuple(chosen[:3].tolist())
    assert [entry.label for entry in group.class_predictions] == [0, 1]
    assert [entry.row_count for entry in group.class_predictions] == np.bincount(predicted).tolist()
    assert [entry.mean_probability for entry in group.class_predictions] == pytest.approx(means.tolist())
    # without labels, nobody knows which rows are wrong
    assert (group.metrics, group.wrong_row_count, group.wrong_rows, group.mean_value) == (None, None, (), None)


def test_labels_add_the_metrics_and_the_wrong_rows(
    edit_ebm: ExplainableBoostingClassifier,
    edit_data: PandasFrame,
) -> None:
    chosen = np.flatnonzero(edit_data["score"].to_numpy() > 0.5)
    labels = np.asarray(edit_ebm.predict(edit_data)).copy()
    wrong = chosen[[1, 4, 5]]
    labels[wrong] = 1 - labels[wrong]
    # a wrong row outside the group does not count
    outside = np.flatnonzero(edit_data["score"].to_numpy() <= 0.5)[0]
    labels[outside] = 1 - labels[outside]
    group = describe_rows(edit_ebm, as_frame(edit_data), [ADULTS], labels=labels, row_limit=2)
    assert group.wrong_row_count == 3
    assert group.wrong_rows == tuple(wrong[:2].tolist())
    assert isinstance(group.metrics, ClassifierMetrics)
    assert group.metrics.accuracy == pytest.approx(1 - 3 / len(chosen))


def test_a_multiclass_group_has_an_entry_for_each_class(
    multiclass_edit_ebm: ExplainableBoostingClassifier,
    edit_data: PandasFrame,
) -> None:
    group = describe_rows(multiclass_edit_ebm, as_frame(edit_data))
    assert [entry.label for entry in group.class_predictions] == multiclass_edit_ebm.classes_.tolist()
    assert sum(entry.row_count for entry in group.class_predictions) == group.row_count == len(edit_data)
    # the default limit of the row numbers
    assert len(group.rows) == 20


def test_a_regressor_has_a_mean_value_and_no_wrong_rows(
    edit_regressor: ExplainableBoostingRegressor,
    edit_data: PandasFrame,
) -> None:
    predicted = np.asarray(edit_regressor.predict(edit_data))
    group = describe_rows(edit_regressor, as_frame(edit_data), labels=predicted + 1)
    assert group.mean_value == pytest.approx(float(predicted.mean()))
    assert group.class_predictions == ()
    assert isinstance(group.metrics, RegressorMetrics)
    assert group.metrics.mae == pytest.approx(1.0)
    assert group.wrong_row_count is None


def test_a_group_with_no_row_has_no_prediction(
    edit_ebm: ExplainableBoostingClassifier,
    edit_data: PandasFrame,
) -> None:
    nobody = RowCondition("score", "greater_than", 1e9)
    labels = np.zeros(len(edit_data))
    assert describe_rows(edit_ebm, as_frame(edit_data), [nobody], labels=labels) == RowGroup(0, len(edit_data), ())


def test_the_data_needs_the_columns_of_the_model(
    edit_ebm: ExplainableBoostingClassifier,
    edit_data: PandasFrame,
) -> None:
    with pytest.raises(InvalidInstanceError, match=r"no column for these features: \['score'\]"):
        describe_rows(edit_ebm, as_frame(edit_data.drop(columns="score")))
