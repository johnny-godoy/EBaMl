"""Tests of the tool that counts rows, called as a function on a store."""

import pytest

from ebaml.core.exceptions import InvalidInstanceError
from ebaml.edit.edits import Shift
from ebaml.edit.row_conditions import RowOperator
from ebaml.edit.selections import WholeGraph
from ebaml.mcp.model_store import ModelStore
from ebaml.mcp.row_tools import RowConditionArgument, get_row_counts
from tests.unit.ebaml.conftest import FittedClassifier, as_frame

POSITIVE = RowConditionArgument(feature="c", operator=RowOperator.EQUALS, value="x")


def test_the_tool_counts_the_rows_that_meet_the_conditions(continuous_ebm: FittedClassifier) -> None:
    ebm, data = continuous_ebm
    labelled = data.assign(outcome=ebm.predict(data))
    result = get_row_counts(ModelStore(ebm=ebm, data=as_frame(labelled), label_column="outcome"), [POSITIVE])
    assert result.group.row_count == (data["c"] == "x").sum()
    assert result.group.wrong_row_count == 0
    assert result.note is None


def test_without_labels_the_tool_says_that_it_knows_no_accuracy(continuous_ebm: FittedClassifier) -> None:
    ebm, data = continuous_ebm
    result = get_row_counts(ModelStore(ebm=ebm, data=as_frame(data)))
    assert result.group.row_count == len(data)
    assert result.group.metrics is None
    assert result.note is not None
    assert "no label column (--labels)" in result.note


def test_the_tool_counts_the_predictions_of_the_asked_revision(continuous_ebm: FittedClassifier) -> None:
    ebm, data = continuous_ebm
    store = ModelStore(ebm=ebm, data=as_frame(data))
    store.editing().apply(Shift("a", WholeGraph(), 50.0), "Every person gets the second class")
    current, original = get_row_counts(store), get_row_counts(store, revision="original")
    assert [entry.row_count for entry in current.group.class_predictions] == [0, len(data)]
    assert original.group.class_predictions[0].row_count > 0
    assert (current.session.revision, original.session.revision) == (store.editing().revision, "original")


def test_the_tool_needs_data(continuous_ebm: FittedClassifier) -> None:
    ebm, _ = continuous_ebm
    with pytest.raises(InvalidInstanceError, match="Start it with --data"):
        get_row_counts(ModelStore(ebm=ebm))
