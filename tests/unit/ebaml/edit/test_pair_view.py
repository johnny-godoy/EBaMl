"""Tests for the view of a pair term."""

import numpy as np
import pytest

from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.core.exceptions import SelectionError
from ebaml.edit.model_view import class_views, term_view
from ebaml.edit.pair_view import pair_term_names, pair_view


def test_the_names_of_the_pair_terms_are_the_terms_of_two_features(edit_ebm: ExplainableBoostingClassifier) -> None:
    assert pair_term_names(edit_ebm) == ["age & score", "score & grade"]


def test_a_pair_view_has_one_axis_for_each_feature_with_the_cuts_of_its_own_level(
    edit_ebm: ExplainableBoostingClassifier,
) -> None:
    view = pair_view(edit_ebm, "age & score")
    shape = np.asarray(edit_ebm.term_scores_[view.term]).shape
    assert (view.rows.feature_name, view.columns.feature_name) == ("age", "score")
    assert (view.rows.real_bin_count, view.columns.real_bin_count) == (shape[0] - 2, shape[1] - 2)
    assert len(view.rows.bin_edges()) == shape[0] - 2
    assert view.rows.bin_edges() != term_view(edit_ebm, "age").bin_edges()
    assert view.scores.shape == view.weights.shape == shape


def test_a_pair_view_reads_the_categories_of_a_categorical_axis(edit_ebm: ExplainableBoostingClassifier) -> None:
    view = pair_view(edit_ebm, "score & grade")
    assert view.columns.categories() == ["low", "mid", "high"]


def test_a_pair_view_names_a_cell_and_a_block_of_cells(edit_ebm: ExplainableBoostingClassifier) -> None:
    view = pair_view(edit_ebm, "age & score")
    assert view.cell_label(0, view.columns.unseen_position) == "age missing, score unseen"
    text = view.describe_cells((1, 2), (3,))
    assert text.startswith("2 cells of age & score (age ")
    assert view.describe_cells((1,), (3,)).startswith("1 cell of age & score")


def test_a_pair_view_of_one_class_reads_the_scores_of_that_class(
    multiclass_edit_ebm: ExplainableBoostingClassifier,
) -> None:
    view = pair_view(multiclass_edit_ebm, "age & group")
    views = class_views(view, "mid")
    assert views[0].class_label == "mid"
    assert views[0].scores.shape == view.all_scores.shape[:-1]
    assert np.array_equal(views[0].scores, view.all_scores[..., list(multiclass_edit_ebm.classes_).index("mid")])
    assert len(class_views(view, None)) == len(multiclass_edit_ebm.classes_)


def test_an_unknown_pair_term_raises_and_names_the_pair_terms(edit_ebm: ExplainableBoostingClassifier) -> None:
    with pytest.raises(SelectionError, match=r"no pair term 'age'.*\['age & score', 'score & grade'\]"):
        pair_view(edit_ebm, "age")
