"""Tests for the edits of a pair term."""

import copy

import numpy as np
import pytest

from ebaml.core.ebm_classes import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from ebaml.core.exceptions import EditError, SelectionError
from ebaml.edit.bin_edits import Rebin
from ebaml.edit.edits import Edit
from ebaml.edit.model_view import term_view
from ebaml.edit.pair_edits import PurifyPairTerm, ScalePairTerm, SetCells, ShiftCells, ZeroPairTerm
from ebaml.edit.pair_view import pair_view
from ebaml.edit.selections import Bins, Categories, UnseenBin, WholeGraph
from tests.unit.ebaml.conftest import PandasFrame
from tests.unit.ebaml.edit.conftest import assert_consistent

type Model = ExplainableBoostingClassifier | ExplainableBoostingRegressor


def _applied(edit: Edit, ebm: Model) -> Model:
    after = copy.deepcopy(ebm)
    edit.run(after)
    return after


def _predictions(ebm: Model, data: PandasFrame) -> np.ndarray:
    if isinstance(ebm, ExplainableBoostingRegressor):
        return np.asarray(ebm.predict(data), dtype=float)
    return np.asarray(ebm.predict_proba(data), dtype=float)


def test_shift_cells_adds_the_value_to_the_selected_block_only(
    edit_ebm: ExplainableBoostingClassifier,
    edit_data: PandasFrame,
) -> None:
    after = _applied(ShiftCells("age & score", Bins(0, 1), Bins(2, 4), 0.5), edit_ebm)
    block = np.ix_([1, 2], [3, 4, 5])
    before = np.asarray(edit_ebm.term_scores_[4])
    assert np.allclose(after.term_scores_[4][block], before[block] + 0.5)
    mask = np.ones(before.shape, dtype=bool)
    mask[block] = False
    assert np.array_equal(after.term_scores_[4][mask], before[mask])
    assert not after.standard_deviations_[4][block].any()
    assert np.array_equal(after.term_scores_[0], edit_ebm.term_scores_[0])
    assert_consistent(after, edit_data)


def test_shift_cells_takes_a_row_with_the_whole_graph_as_the_columns(edit_ebm: ExplainableBoostingClassifier) -> None:
    after = _applied(ShiftCells("age & score", Bins(3, 3), delta=1.0), edit_ebm)
    before = np.asarray(edit_ebm.term_scores_[4])
    assert np.allclose(after.term_scores_[4][4, 1:-1], before[4, 1:-1] + 1.0)
    assert np.array_equal(after.term_scores_[4][4, [0, -1]], before[4, [0, -1]])
    assert np.array_equal(after.term_scores_[4][5:], before[5:])


def test_an_edit_reports_the_pair_term_and_the_positions_of_its_cells(edit_ebm: ExplainableBoostingClassifier) -> None:
    after = copy.deepcopy(edit_ebm)
    outcome = SetCells("age & score", Bins(0, 1), UnseenBin(), 0.0).run(after)
    width = np.asarray(edit_ebm.term_scores_[4]).shape[1]
    assert (outcome.feature, outcome.pair_term) == (None, "age & score")
    assert outcome.row_positions == (1, 2)
    assert outcome.column_positions == (width - 1,)
    assert outcome.description.startswith("Set 2 cells of age & score (age ")
    assert outcome.description.endswith("to 0")


def test_set_cells_sets_the_selected_cells_of_one_class_of_a_multiclass_model(
    multiclass_edit_ebm: ExplainableBoostingClassifier,
) -> None:
    ebm = multiclass_edit_ebm
    column = list(ebm.classes_).index("mid")
    after = _applied(SetCells("age & group", Bins(0, 0), Categories(["x"]), 0.75, class_label="mid"), ebm)
    assert after.term_scores_[4][1, 1, column] == pytest.approx(0.75)
    assert np.array_equal(np.delete(after.term_scores_[4][1, 1], column), np.delete(ebm.term_scores_[4][1, 1], column))
    every = _applied(SetCells("age & group", Bins(0, 0), Categories(["x"]), 0.75), ebm)
    assert np.allclose(every.term_scores_[4][1, 1], 0.75)
    outcome = SetCells("age & group", Bins(0, 0), Categories(["x"]), 0.75, class_label="mid").run(copy.deepcopy(ebm))
    assert outcome.description.endswith("for the class 'mid' to 0.75")


def test_a_pair_edit_names_each_wrong_term_and_class(
    edit_ebm: ExplainableBoostingClassifier,
    multiclass_edit_ebm: ExplainableBoostingClassifier,
) -> None:
    with pytest.raises(SelectionError, match="no pair term 'age'"):
        ShiftCells("age", WholeGraph(), delta=1.0).run(copy.deepcopy(edit_ebm))
    with pytest.raises(SelectionError, match="no class"):
        ShiftCells("age & group", WholeGraph(), delta=1.0, class_label="nobody").run(copy.deepcopy(multiclass_edit_ebm))
    with pytest.raises(SelectionError, match="Bins"):
        ShiftCells("age & score", Bins(0, 9999), delta=1.0).run(copy.deepcopy(edit_ebm))


def test_scale_pair_term_multiplies_every_score_and_zero_pair_term_clears_them(
    edit_ebm: ExplainableBoostingClassifier,
    multiclass_edit_ebm: ExplainableBoostingClassifier,
) -> None:
    scaled = _applied(ScalePairTerm("age & score", -2.0), edit_ebm)
    assert np.allclose(scaled.term_scores_[4], np.asarray(edit_ebm.term_scores_[4]) * -2.0)
    assert np.array_equal(scaled.term_scores_[5], edit_ebm.term_scores_[5])
    assert np.array_equal(scaled.intercept_, edit_ebm.intercept_)
    zeroed = _applied(ZeroPairTerm("age & score"), edit_ebm)
    assert not zeroed.term_scores_[4].any()
    assert not zeroed.bagged_scores_[4].any()
    assert not zeroed.standard_deviations_[4].any()
    one_class = _applied(ZeroPairTerm("age & group", class_label="high"), multiclass_edit_ebm)
    column = list(multiclass_edit_ebm.classes_).index("high")
    assert not one_class.term_scores_[4][..., column].any()
    assert np.array_equal(
        np.delete(one_class.term_scores_[4], column, axis=-1),
        np.delete(multiclass_edit_ebm.term_scores_[4], column, axis=-1),
    )
    outcome = ScalePairTerm("age & group", 0.5).run(copy.deepcopy(multiclass_edit_ebm))
    assert outcome.description == "Multiply the scores of age & group for each class by 0.5"
    assert ZeroPairTerm("age & score").run(copy.deepcopy(edit_ebm)).description == "Set every score of age & score to 0"


def _weighted_mean_along(view_scores: np.ndarray, weights: np.ndarray, axis: int) -> np.ndarray:
    totals = weights.sum(axis=axis)
    return np.divide((view_scores * weights).sum(axis=axis), totals, out=np.zeros_like(totals), where=totals > 0)


@pytest.mark.parametrize("term", ["age & score", "score & grade"])
def test_purify_keeps_every_prediction_and_leaves_no_mean_in_a_row_or_a_column(
    edit_ebm: ExplainableBoostingClassifier,
    edit_data: PandasFrame,
    term: str,
) -> None:
    after = _applied(PurifyPairTerm(term), edit_ebm)
    assert np.allclose(_predictions(after, edit_data), _predictions(edit_ebm, edit_data), atol=1e-9)
    pair_after = pair_view(after, term)
    weights = pair_after.weights
    assert np.allclose(_weighted_mean_along(pair_after.scores, weights, 0), 0.0, atol=1e-9)
    assert np.allclose(_weighted_mean_along(pair_after.scores, weights, 1), 0.0, atol=1e-9)
    assert_consistent(after, edit_data)


def test_purify_moves_the_means_into_the_main_effects_and_leaves_the_other_pair_terms(
    edit_ebm: ExplainableBoostingClassifier,
) -> None:
    after = _applied(PurifyPairTerm("age & score"), edit_ebm)
    pair_cuts = {left for left, _ in pair_view(after, "age & score").rows.bin_edges()[1:]}
    assert pair_cuts <= {left for left, _ in term_view(after, "age").bin_edges()[1:]}
    assert not np.allclose(term_view(after, "age").scores, term_view(edit_ebm, "age").scores)
    assert np.array_equal(after.term_scores_[5], edit_ebm.term_scores_[5])


def test_purify_splits_a_coarse_main_effect_at_the_cuts_of_the_pair_term_and_keeps_the_predictions(
    edit_ebm: ExplainableBoostingClassifier,
    edit_data: PandasFrame,
) -> None:
    coarse = _applied(Rebin("age", WholeGraph(), 4), edit_ebm)
    after = _applied(PurifyPairTerm("age & score"), coarse)
    assert len(term_view(after, "age").bin_edges()) > len(term_view(coarse, "age").bin_edges())
    pair_cuts = {left for left, _ in pair_view(after, "age & score").rows.bin_edges()[1:]}
    assert pair_cuts <= {left for left, _ in term_view(after, "age").bin_edges()[1:]}
    assert np.allclose(_predictions(after, edit_data), _predictions(coarse, edit_data), atol=1e-9)


@pytest.mark.parametrize("kind", ["binary", "multiclass", "regressor"])
def test_purify_keeps_the_predictions_of_each_kind_of_model(
    partial_models: dict[tuple[str, str], tuple[Model, PandasFrame]],
    kind: str,
) -> None:
    ebm, data = partial_models[kind, "interaction"]
    after = _applied(PurifyPairTerm("a & b"), ebm)
    assert np.allclose(_predictions(after, data), _predictions(ebm, data), atol=1e-9)
    assert_consistent(after, data)


def test_purify_describes_the_move(edit_ebm: ExplainableBoostingClassifier) -> None:
    outcome = PurifyPairTerm("age & score").run(copy.deepcopy(edit_ebm))
    assert outcome.description == (
        "Purify age & score: move the means of its rows and columns into the main effects of age and score"
    )
    assert outcome.pair_term == "age & score"


def test_purify_refuses_a_pair_term_without_training_weight(edit_ebm: ExplainableBoostingClassifier) -> None:
    ebm = copy.deepcopy(edit_ebm)
    ebm.bin_weights_[4] = np.zeros_like(ebm.bin_weights_[4])
    with pytest.raises(EditError, match="No cell of 'age & score' has training weight"):
        PurifyPairTerm("age & score").run(ebm)
