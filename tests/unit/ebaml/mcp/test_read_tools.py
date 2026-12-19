"""Tests of the tools that read an EBM."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from ebaml.core.ebm_classes import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from ebaml.core.exceptions import EditError, InvalidInstanceError
from ebaml.edit.edit_session import RevisionInfo
from ebaml.edit.edits import Scale, SetScores
from ebaml.edit.selections import Bins
from ebaml.graphs.pair_graph import PairGraph
from ebaml.graphs.token_budget import check_token_budget
from ebaml.mcp import read_tools
from ebaml.mcp.model_store import ModelStore
from ebaml.mcp.read_tools import graph_text, list_features, model_summary
from tests.unit.ebaml.conftest import FittedClassifier, frame_of_columns


def test_summary_of_a_binary_classifier(continuous_ebm: FittedClassifier) -> None:
    ebm, _ = continuous_ebm
    summary = model_summary(ModelStore(ebm=ebm))
    assert summary.kind == "BinaryClassifier"
    assert summary.outputs == ["1"]
    assert summary.classes == [0, 1]
    assert summary.feature_count == 3
    assert (summary.pair_terms, summary.zero_pair_terms) == ([], [])
    assert len(summary.intercept) == 1
    assert "log-odds" in summary.score_meaning


def test_summary_of_a_regressor_has_no_classes(regression_ebm: ExplainableBoostingRegressor) -> None:
    """A regressor stores its intercept as a plain float, not as an array."""
    summary = model_summary(ModelStore(ebm=regression_ebm))
    assert summary.kind == "Regressor"
    assert summary.classes == []
    assert len(summary.intercept) == 1


def test_summary_of_a_multiclass_classifier_has_one_intercept_per_class(
    multiclass_ebm: ExplainableBoostingClassifier,
) -> None:
    summary = model_summary(ModelStore(ebm=multiclass_ebm))
    assert summary.kind == "MulticlassClassifier"
    assert sorted(summary.classes) == ["high", "low", "mid"]
    assert len(summary.intercept) == 3


def test_summary_names_the_pair_terms(interaction_ebm: ExplainableBoostingClassifier) -> None:
    summary = model_summary(ModelStore(ebm=interaction_ebm))
    assert (summary.pair_terms, summary.zero_pair_terms) == (["p & q"], [])
    assert summary.feature_count == 2


def test_summary_names_a_pair_term_whose_scores_are_all_zero_apart(
    zero_pair_models: dict[str, tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, Any]],
) -> None:
    # contract 4: a pair term that changes no prediction is absent, and the summary still names it
    ebm, _ = zero_pair_models["binary"]
    (term,) = [name for name in ebm.term_names_ if " & " in name]
    summary = model_summary(ModelStore(ebm=ebm))
    assert (summary.pair_terms, summary.zero_pair_terms) == ([], [term])


def test_the_list_holds_the_pair_terms_with_their_features_and_importance(
    interaction_ebm: ExplainableBoostingClassifier,
) -> None:
    listing = list_features(ModelStore(ebm=interaction_ebm))
    (pair_term,) = listing.pair_terms
    position = list(interaction_ebm.term_names_).index("p & q")
    assert (pair_term.name, pair_term.features) == ("p & q", ["p", "q"])
    assert pair_term.importance == pytest.approx(interaction_ebm.term_importances()[position])
    assert [feature.name for feature in listing.features] != []


def test_the_pair_terms_are_sorted_by_importance_and_skip_a_zero_term(
    fit_ebm: Callable[..., ExplainableBoostingClassifier | ExplainableBoostingRegressor],
    zero_pair_models: dict[str, tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, Any]],
) -> None:
    rows = np.arange(300)
    data = frame_of_columns({"p": rows, "q": rows % 7, "r": rows % 5})
    target = ((rows % 5) * (rows % 7 % 3) + (rows % 5) * (rows % 7 % 2) > 3).astype(int)
    ebm = fit_ebm(data, target, interactions=[(0, 1), (1, 2)], random_state=0)
    importances = [pair_term.importance for pair_term in list_features(ModelStore(ebm=ebm)).pair_terms]
    assert len(importances) == 2
    assert importances == sorted(importances, reverse=True)
    zero_model, _ = zero_pair_models["binary"]
    assert list_features(ModelStore(ebm=zero_model)).pair_terms == []


def test_features_are_sorted_by_importance(continuous_ebm: FittedClassifier) -> None:
    ebm, _ = continuous_ebm
    features = list_features(ModelStore(ebm=ebm)).features
    importances = [feature.importance for feature in features]
    assert importances == sorted(importances, reverse=True)
    assert features[0].name == "a"
    assert {feature.type for feature in features} == {"continuous", "nominal"}


def test_graph_text_names_the_feature(continuous_ebm: FittedClassifier) -> None:
    ebm, _ = continuous_ebm
    text = graph_text(ModelStore(ebm=ebm), "c", max_tokens=1000)
    assert "x" in text
    assert text != graph_text(ModelStore(ebm=ebm), "c", normalization="min_max", max_tokens=1000)


def test_graph_text_of_an_unknown_feature_is_an_error(
    continuous_ebm: FittedClassifier,
) -> None:
    ebm, _ = continuous_ebm
    with pytest.raises(
        InvalidInstanceError,
        match=r"no feature or pair term 'zzz'\. The features are \['a', 'b', 'c'\]",
    ):
        graph_text(ModelStore(ebm=ebm), "zzz")


def test_graph_text_of_a_pair_term_is_its_table(interaction_ebm: ExplainableBoostingClassifier) -> None:
    store = ModelStore(ebm=interaction_ebm)
    note, text = graph_text(store, "p & q").split("\n", 1)
    assert note == "Revision original. The head is original, and it holds 0 applied edits."
    assert "Term Name: p & q" in text
    # a pair term reads its own budget, so the default leaves the table whole
    assert text == PairGraph.from_ebm(interaction_ebm, "p & q").to_text(check_budget=check_token_budget)


def test_one_max_tokens_bounds_a_feature_and_a_pair_term(interaction_ebm: ExplainableBoostingClassifier) -> None:
    store = ModelStore(ebm=interaction_ebm)
    assert len(graph_text(store, "p & q", max_tokens=1000)) < len(graph_text(store, "p & q"))
    assert len(graph_text(store, "p", max_tokens=700)) < len(graph_text(store, "p"))


def test_the_graph_text_of_a_feature_names_its_pair_terms(interaction_ebm: ExplainableBoostingClassifier) -> None:
    note = graph_text(ModelStore(ebm=interaction_ebm), "p").split("\n", 1)[0]
    assert note.endswith(
        "The graph shows the main effect of the feature only. The feature also acts in these pair terms, which the"
        " graph does not show: p & q.",
    )


def test_a_small_max_tokens_gives_a_shorter_graph_text(
    continuous_ebm: FittedClassifier,
) -> None:
    """Bug: ``max_tokens`` had no effect, because ``graph_text`` passed no ``check_budget`` to ``to_text``."""
    ebm, _ = continuous_ebm
    store = ModelStore(ebm=ebm)
    with pytest.warns(UserWarning, match="above the budget"):
        short = graph_text(store, "a", max_tokens=1500)
    with pytest.warns(UserWarning, match="above the budget"):
        long = graph_text(store, "a", max_tokens=3000)
    assert len(short) < len(long)


def test_each_read_tool_uses_the_edited_copy_and_a_revision_reads_an_earlier_model(
    continuous_ebm: FittedClassifier,
) -> None:
    ebm, _ = continuous_ebm
    store = ModelStore(ebm=ebm)
    original_text = graph_text(store, "a")
    original_importance = list_features(store).features[0].importance
    store.editing().apply(Scale("a", 0.0), "The model must not use a")
    edit = store.editing().revision
    assert graph_text(store, "a") != original_text
    assert graph_text(store, "a", revision="original").split("\n", 1)[1] == original_text.split("\n", 1)[1]
    assert graph_text(store, "a", revision=edit) == graph_text(store, "a")
    features = list_features(store)
    assert "a" not in [feature.name for feature in features.features[:1]]
    assert list_features(store, "original").features[0].importance == original_importance
    assert features.session == RevisionInfo(edit, edit, 1)
    assert model_summary(store).session == model_summary(store, edit).session == features.session
    assert model_summary(store, "original").session == RevisionInfo("original", edit, 1)


def test_the_graph_text_says_which_revision_it_reads(continuous_ebm: FittedClassifier) -> None:
    ebm, _ = continuous_ebm
    store = ModelStore(ebm=ebm)
    assert graph_text(store, "a").startswith("Revision original. The head is original, and it holds 0 applied edits.\n")
    store.editing().apply(Scale("a", 2.0), "Double a")
    head = store.editing().revision
    assert graph_text(store, "a", revision="original").startswith(
        f"Revision original. The head is {head}, and it holds 1 applied edits.\n",
    )


def test_a_read_of_an_unknown_revision_is_an_error(continuous_ebm: FittedClassifier) -> None:
    ebm, _ = continuous_ebm
    store = ModelStore(ebm=ebm)
    for read in (model_summary, list_features):
        with pytest.raises(EditError, match="no revision 'abc'"):
            read(store, "abc")
    with pytest.raises(EditError, match="no revision 'abc'"):
        graph_text(store, "a", revision="abc")


def test_graph_picture_draws_the_graph_of_the_revision(continuous_ebm: FittedClassifier) -> None:
    ebm, _ = continuous_ebm
    store = ModelStore(ebm=ebm)
    original = read_tools.graph_picture(store, "a")
    store.editing().apply(SetScores("a", Bins(0, 1), 5.0), "Raise the lowest bins")
    edited = read_tools.graph_picture(store, "a")
    assert read_tools.graph_picture(store, "a", revision="original").png == original.png
    assert edited.png != original.png
    assert edited.note.startswith(f"Revision {store.editing().revision}.")


def test_graph_picture_names_no_interaction_of_a_model_without_one(continuous_ebm: FittedClassifier) -> None:
    picture = read_tools.graph_picture(ModelStore(ebm=continuous_ebm[0]), "b")
    assert "pair term" not in picture.note
    assert picture.png.startswith(b"\x89PNG")


def test_graph_picture_names_only_the_interaction_terms_of_its_feature(
    partial_models: dict[tuple[str, str], tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, Any]],
) -> None:
    ebm, _ = partial_models["binary", "interaction"]
    names = list(ebm.feature_names_in_)
    pair, term = next(
        (name, features)
        for name, features in zip(ebm.term_names_, ebm.term_features_, strict=True)
        if len(features) > 1
    )
    outside = next(name for index, name in enumerate(names) if index not in term)
    store = ModelStore(ebm=ebm)
    assert read_tools.graph_picture(store, names[term[0]]).note.endswith(
        f"The feature also acts in these pair terms, which the image does not show: {pair}.",
    )
    assert "pair term" not in read_tools.graph_picture(store, outside).note
    # a pair term shows itself, so its note names no other term
    pair_picture = read_tools.graph_picture(store, pair)
    assert "pair term" not in pair_picture.note
    assert pair_picture.png.startswith(b"\x89PNG")
