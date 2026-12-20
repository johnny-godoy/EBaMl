"""Tests of the tools that list the bins of a term."""

import pytest

from ebaml.core.custom_types import JSONMapping
from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.core.exceptions import SelectionError
from ebaml.edit.edit_session import RevisionInfo
from ebaml.edit.model_view import term_view
from ebaml.edit.pair_view import pair_view
from ebaml.mcp import bin_lists, edit_tools
from ebaml.mcp.model_store import ModelStore
from tests.unit.ebaml.conftest import FittedClassifier, PandasFrame, as_frame

RAISE_LOW_BINS: JSONMapping = {
    "kind": "Shift",
    "feature": "a",
    "selection": {"kind": "Bins", "first": 0, "last": 1},
    "delta": 0.5,
}


@pytest.fixture
def store(continuous_ebm: FittedClassifier) -> ModelStore:
    ebm, data = continuous_ebm
    return ModelStore(ebm=ebm, data=as_frame(data))


def test_list_bins_gives_the_number_the_edges_the_weight_and_the_score_of_each_real_bin(store: ModelStore) -> None:
    listing = bin_lists.list_feature_bins(store, "a")
    view = term_view(store.read().model, "a")
    assert listing.feature_type == "continuous"
    assert [info.number for info in listing.bins] == list(range(view.real_bin_count))
    assert [info.score for info in listing.bins] == view.scores[1:-1].tolist()
    assert [info.weight for info in listing.bins] == view.weights[1:-1].tolist()
    assert sum(
        info.weight_share for info in listing.bins
    ) + listing.missing.weight_share + listing.unseen.weight_share == (pytest.approx(1.0))
    assert [(info.left, info.right) for info in listing.bins] == view.bin_edges()
    assert all(info.label == view.label(info.number + 1) for info in listing.bins if info.number is not None)
    assert listing.missing.label == "missing"
    assert listing.unseen.label == "unseen"
    assert listing.missing.number is None
    assert listing.unseen.number is None
    assert listing.missing.left is None
    assert listing.pair_terms_using_feature == []
    assert listing.session == RevisionInfo("original", "original", 0)


def test_list_bins_of_a_nominal_feature_names_the_categories_and_has_no_edges(store: ModelStore) -> None:
    listing = bin_lists.list_feature_bins(store, "c")
    assert [info.label for info in listing.bins] == ["x", "y"]
    assert [info.number for info in listing.bins] == [0, 1]
    assert all(info.left is None and info.right is None for info in listing.bins)


def test_list_bins_reads_the_revision_that_the_caller_names(store: ModelStore) -> None:
    before = bin_lists.list_feature_bins(store, "a")
    edit_tools.apply_edit(store, edit_tools.parse_edit(RAISE_LOW_BINS), "Raise the lowest bins")
    after = bin_lists.list_feature_bins(store, "a")
    assert before.bins[0].score is not None
    assert after.bins[0].score == pytest.approx(before.bins[0].score + 0.5)
    earlier = bin_lists.list_feature_bins(store, "a", "original")
    assert earlier.bins == before.bins
    assert earlier.session == RevisionInfo("original", after.session.head, 1)


def test_list_bins_names_the_pair_terms_that_use_the_feature(interaction_ebm: ExplainableBoostingClassifier) -> None:
    listing = bin_lists.list_feature_bins(ModelStore(ebm=interaction_ebm), "p")
    assert listing.pair_terms_using_feature == ["p & q"]


def test_list_bins_of_an_unknown_feature_lists_the_features(store: ModelStore) -> None:
    with pytest.raises(SelectionError, match=r"no feature 'zzz'. The features are \['a', 'b', 'c'\]"):
        bin_lists.list_feature_bins(store, "zzz")


def test_list_bins_of_a_pair_term_lists_the_bins_of_its_rows_and_columns(
    interaction_ebm: ExplainableBoostingClassifier,
) -> None:
    listing = bin_lists.list_pair_bins(ModelStore(ebm=interaction_ebm), "p & q")
    view = pair_view(interaction_ebm, "p & q")
    assert (listing.term, listing.rows.feature, listing.columns.feature) == ("p & q", "p", "q")
    assert [info.number for info in listing.rows.bins] == list(range(view.rows.real_bin_count))
    assert [(info.left, info.right) for info in listing.rows.bins] == view.rows.bin_edges()
    assert [info.weight for info in listing.columns.bins] == view.weights.sum(axis=0)[1:-1].tolist()
    assert listing.rows.missing.label == "missing"
    assert listing.columns.unseen.number is None
    for axis in (listing.rows, listing.columns):
        shares = [info.weight_share for info in axis.bins]
        assert sum(shares) + axis.missing.weight_share + axis.unseen.weight_share == pytest.approx(1.0)
    assert listing.classes == []


def test_list_bins_of_a_pair_term_of_a_multiclass_model_names_the_classes(
    partial_models: dict[tuple[str, str], tuple[ExplainableBoostingClassifier, PandasFrame]],
) -> None:
    ebm, _ = partial_models["multiclass", "interaction"]
    listing = bin_lists.list_pair_bins(ModelStore(ebm=ebm), "a & b")
    assert listing.classes == ["high", "low", "mid"]
    assert listing.rows.bins[0].weight_share == pytest.approx(
        pair_view(ebm, "a & b").weights.sum(axis=1)[1] / pair_view(ebm, "a & b").weights.sum(),
    )


def test_list_bins_names_the_pair_terms_when_the_term_is_unknown(
    interaction_ebm: ExplainableBoostingClassifier,
) -> None:
    with pytest.raises(SelectionError, match="no feature 'p & z'"):
        bin_lists.list_bins(ModelStore(ebm=interaction_ebm), "p & z")


def test_list_bins_gives_the_list_of_the_kind_of_term_that_the_name_gives(
    interaction_ebm: ExplainableBoostingClassifier,
) -> None:
    store = ModelStore(ebm=interaction_ebm)
    assert isinstance(bin_lists.list_bins(store, "p"), bin_lists.BinList)
    assert isinstance(bin_lists.list_bins(store, "p & q"), bin_lists.PairBinList)


def test_the_bins_of_a_multiclass_model_hold_the_score_of_each_class(
    multiclass_ebm: ExplainableBoostingClassifier,
) -> None:
    store = ModelStore(ebm=multiclass_ebm)
    listed = bin_lists.list_feature_bins(store, "a")
    scores = term_view(multiclass_ebm, "a").scores
    assert listed.classes == ["high", "low", "mid"]
    assert listed.bins[0].score is None
    assert listed.bins[0].class_scores == scores[1].tolist()
    assert listed.missing.class_scores == scores[0].tolist()
