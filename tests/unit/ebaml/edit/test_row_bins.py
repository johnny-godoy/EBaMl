"""Tests for the bins of one set of rows that several classifiers share."""

import copy
from collections.abc import Callable

import numpy as np
import pytest

from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.edit.row_bins import RowBins
from tests.unit.ebaml.conftest import PandasFrame
from tests.unit.ebaml.edit.conftest import move_cuts, rename_categories


def _shifted(classifier: ExplainableBoostingClassifier, shift: float) -> ExplainableBoostingClassifier:
    """Copy a classifier and add ``shift`` to every term score, so the scores differ and the bins stay.

    Returns
    -------
    ExplainableBoostingClassifier
        The copy.

    """
    shifted = copy.deepcopy(classifier)
    vars(shifted)["term_scores_"] = [scores + shift for scores in classifier.term_scores_]
    return shifted


@pytest.mark.parametrize("model", ["edit_ebm", "multiclass_edit_ebm"])
def test_the_scores_are_the_scores_of_decision_function_bit_for_bit(
    model: str,
    edit_data: PandasFrame,
    request: pytest.FixtureRequest,
) -> None:
    # interpret is the oracle; the models have interactions, whose bins are a tuple of arrays
    classifier: ExplainableBoostingClassifier = request.getfixturevalue(model)
    scores = RowBins(edit_data).classifier_scores(classifier)
    assert scores.dtype == np.float64
    assert scores.tobytes() == np.asarray(classifier.decision_function(edit_data), dtype=np.float64).tobytes()


def test_the_scores_of_no_row_are_empty(edit_ebm: ExplainableBoostingClassifier, edit_data: PandasFrame) -> None:
    no_row = edit_data.iloc[:0]
    assert RowBins(no_row).classifier_scores(edit_ebm).tolist() == edit_ebm.decision_function(no_row).tolist() == []


@pytest.mark.parametrize("model", ["edit_ebm", "multiclass_edit_ebm"])
def test_classifiers_with_equal_bins_bin_the_rows_once(
    model: str,
    edit_data: PandasFrame,
    binnings: list[int],
    request: pytest.FixtureRequest,
) -> None:
    classifier: ExplainableBoostingClassifier = request.getfixturevalue(model)
    shared_rows = RowBins(edit_data)
    for shifted in (classifier, _shifted(classifier, 0.5), _shifted(classifier, -1.0)):
        scores = shared_rows.classifier_scores(shifted)
        assert scores.tolist() == shifted.decision_function(edit_data).tolist()
    assert binnings == [len(edit_data)]


def _move_score_cuts(classifier: ExplainableBoostingClassifier) -> None:
    move_cuts(classifier, 1, 0.01)


def _rename_group_categories(classifier: ExplainableBoostingClassifier) -> None:
    rename_categories(classifier, 2)


@pytest.mark.parametrize("change_bins", [_move_score_cuts, _rename_group_categories])
def test_a_classifier_with_other_bins_bins_the_rows_again(
    change_bins: Callable[[ExplainableBoostingClassifier], None],
    edit_ebm: ExplainableBoostingClassifier,
    edit_data: PandasFrame,
    binnings: list[int],
) -> None:
    rebinned = copy.deepcopy(edit_ebm)
    change_bins(rebinned)
    shared_rows = RowBins(edit_data)
    shared_rows.classifier_scores(edit_ebm)
    scores = shared_rows.classifier_scores(rebinned)
    assert scores.tolist() == rebinned.decision_function(edit_data).tolist()
    assert binnings == [len(edit_data)] * 2
    shared_rows.classifier_scores(_shifted(rebinned, 1.0))
    assert len(binnings) == 2  # the third classifier shares the binning of the second one
