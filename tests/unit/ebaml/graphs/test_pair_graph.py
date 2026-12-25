"""Tests for the graph of a pair term."""

import copy
import itertools
import warnings
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hypothesis_numpy

from ebaml.core.custom_types import FeatureType, Normalization
from ebaml.core.ebm_classes import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from ebaml.core.exceptions import (
    EBMGraphShapeError,
    EBMGraphSimplificationError,
    EBMGraphTokenLimitError,
    InvalidOptionError,
    OptionRangeError,
    UnsupportedModelError,
)
from ebaml.graphs.pair_graph import PAIR_MAX_TOKENS, PairAxis, PairGraph, PairTextOptions
from tests.unit.ebaml.conftest import THREE_FEATURE_TERM, PandasFrame, frame_of_columns
from tests.unit.ebaml.graphs.conftest import Status, checker
from tests.unit.ebaml.graphs.test_ebm_graph import compile_calls_of_a_second_call

type FittedModel = ExplainableBoostingClassifier | ExplainableBoostingRegressor
type PartialModels = dict[tuple[str, str], tuple[FittedModel, PandasFrame]]

INF = float("inf")
ROW = PairAxis("age", "continuous", [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)])
COLUMN = PairAxis("color", "nominal", ["red", "blue"])


def small_graph(classes: tuple[str, ...] = ()) -> PairGraph:
    scores = np.array([[0.0, 1.0], [0.05, 1.0], [2.0, -1.0]])
    stds = np.array([[0.1, 0.2], [0.3, 0.1], [0.1, 0.1]])
    if classes:
        scores = np.stack([scores, -scores], axis=-1)
        stds = np.stack([stds, stds], axis=-1)
    return PairGraph("age & color", ROW, COLUMN, scores, stds, classes)


@pytest.fixture(scope="module")
def mixed_pair_model(fit_ebm: Callable[..., FittedModel]) -> tuple[FittedModel, PandasFrame]:
    random_generator = np.random.default_rng(6)
    data = frame_of_columns({
        "a": random_generator.normal(size=500),
        "c": random_generator.choice(["x", "y", "z"], 500),
    })
    signal = data["a"] * (data["c"] == "x") + random_generator.normal(scale=0.3, size=500)
    return fit_ebm(data, (signal > 0).astype(int), interactions=1, random_state=0), data


def bin_of(axis: PairAxis, value: float | str) -> int:
    bins: list[str | tuple[float, float]] = list(axis.x_vals)
    if axis.feature_type is FeatureType.NOMINAL:
        return bins.index(str(value))
    return next(
        position
        for position, interval in enumerate(bins)
        if isinstance(interval, tuple) and interval[0] <= float(value) < interval[1]
    )


def pair_term(ebm: FittedModel) -> int:
    return next(term for term, features in enumerate(ebm.term_features_) if len(features) == 2)


def check_cells_match_the_model(ebm: FittedModel, data: PandasFrame) -> None:
    term = pair_term(ebm)
    graph = PairGraph.from_ebm(ebm, ebm.term_names_[term], use_feature_bounds=False)
    contributions = np.asarray(ebm.eval_terms(data))[:, term]
    if graph.classes:
        contributions -= contributions.mean(axis=-1, keepdims=True)
    row_values = data[graph.row.feature_name].tolist()
    column_values = data[graph.column.feature_name].tolist()
    for row_value, column_value, contribution in zip(row_values, column_values, contributions, strict=True):
        cell = graph.scores[bin_of(graph.row, row_value), bin_of(graph.column, column_value)]
        assert cell == pytest.approx(contribution, abs=1e-12)


# from_ebm


@pytest.mark.parametrize("kind", ["binary", "multiclass", "regressor"])
def test_each_cell_is_the_score_that_the_model_adds_for_its_pair_of_bins(
    partial_models: PartialModels,
    kind: str,
) -> None:
    # semantic contract 5: the graph agrees with the fitted model, row by row of the training data
    check_cells_match_the_model(*partial_models[kind, "interaction"])


def test_a_pair_with_a_nominal_feature_matches_the_model(mixed_pair_model: tuple[FittedModel, PandasFrame]) -> None:
    check_cells_match_the_model(*mixed_pair_model)


def test_from_ebm_reads_the_names_types_and_bins_of_both_features(
    mixed_pair_model: tuple[FittedModel, PandasFrame],
) -> None:
    ebm, _ = mixed_pair_model
    graph = PairGraph.from_ebm(ebm, "a & c")
    assert (graph.term_name, graph.row.feature_name, graph.column.feature_name) == ("a & c", "a", "c")
    assert (graph.row.feature_type, graph.column.feature_type) == (FeatureType.CONTINUOUS, FeatureType.NOMINAL)
    assert graph.column.x_vals == ["x", "y", "z"]
    # the pair term reads the second level of cuts of a, with the bounds of the feature at its ends
    assert len(graph.row.x_vals) == len(ebm.bins_[0][1]) + 1
    assert graph.row.x_vals[0][0] == ebm.feature_bounds_[0][0]
    assert graph.row.x_vals[-1][1] == ebm.feature_bounds_[0][1]


def test_from_ebm_keeps_the_selected_classes_in_order(partial_models: PartialModels) -> None:
    ebm, _ = partial_models["multiclass", "interaction"]
    every_class = PairGraph.from_ebm(ebm, "a & b")
    selected = PairGraph.from_ebm(ebm, "a & b", classes=["mid", "high"])
    assert selected.classes == ["mid", "high"]
    positions = [list(every_class.classes).index(label) for label in ("mid", "high")]
    assert selected.scores.tolist() == every_class.scores[:, :, positions].tolist()


def test_from_ebm_centres_the_scores_of_each_cell_over_the_classes(partial_models: PartialModels) -> None:
    ebm, _ = partial_models["multiclass", "interaction"]
    graph = PairGraph.from_ebm(ebm, "a & b")
    assert graph.scores.shape[-1] == len(ebm.classes_)
    assert np.allclose(graph.scores.sum(axis=-1), 0.0)


@pytest.mark.parametrize(
    ("normalization", "constant"),
    [(Normalization.MIN_MAX, np.min), (Normalization.Z_SCORE, np.mean), (Normalization.NONE, np.zeros_like)],
)
def test_from_ebm_shifts_every_cell_by_one_constant(
    partial_models: PartialModels,
    normalization: Normalization,
    constant: Callable[[np.ndarray], float | np.ndarray],
) -> None:
    ebm, _ = partial_models["binary", "interaction"]
    raw = PairGraph.from_ebm(ebm, "a & b").scores
    assert PairGraph.from_ebm(ebm, "a & b", normalization).scores == pytest.approx(raw - constant(raw))


def test_from_ebm_keeps_the_standard_deviations_of_the_model(partial_models: PartialModels) -> None:
    ebm, _ = partial_models["binary", "interaction"]
    term = pair_term(ebm)
    graph = PairGraph.from_ebm(ebm, "a & b")
    assert graph.stds.tolist() == np.asarray(ebm.standard_deviations_[term])[1:-1, 1:-1].tolist()


@pytest.mark.parametrize("name", ["a", "a & c", "bogus"])
def test_from_ebm_rejects_a_name_that_is_not_a_pair_term(partial_models: PartialModels, name: str) -> None:
    ebm, _ = partial_models["binary", "interaction"]
    with pytest.raises(InvalidOptionError, match=name) as raised:
        PairGraph.from_ebm(ebm, name)
    assert "a & b" in str(raised.value)


def test_from_ebm_rejects_a_model_with_a_term_of_three_features(
    three_feature_model: tuple[ExplainableBoostingClassifier, PandasFrame],
) -> None:
    ebm, _ = three_feature_model
    with pytest.raises(UnsupportedModelError, match=THREE_FEATURE_TERM):
        PairGraph.from_ebm(ebm, "a & b")


def test_from_ebm_of_a_subclass_returns_the_subclass(partial_models: PartialModels) -> None:
    class SubGraph(PairGraph):
        """A subclass, to check that the methods that return ``Self`` keep it."""

    ebm, _ = partial_models["binary", "interaction"]
    assert type(SubGraph.from_ebm(ebm, "a & b")) is SubGraph


# the shape


@pytest.mark.parametrize(
    ("scores", "stds", "classes"),
    [
        (np.zeros((3, 3)), np.zeros((3, 3)), ()),
        (np.zeros((3, 2)), np.zeros((3, 3)), ()),
        (np.zeros((3, 2)), np.zeros((3, 2)), ("a", "b")),
        (np.zeros((3, 2, 3)), np.zeros((3, 2, 3)), ("a", "b")),
    ],
)
def test_a_graph_rejects_scores_that_do_not_fit_its_bins_and_classes(
    scores: np.ndarray,
    stds: np.ndarray,
    classes: tuple[str, ...],
) -> None:
    with pytest.raises(EBMGraphShapeError, match=r"need the shape \(3, 2"):
        PairGraph("age & color", ROW, COLUMN, scores, stds, classes)


def test_a_graph_converts_nested_lists_to_arrays() -> None:
    graph = PairGraph("age & color", ROW, COLUMN, [[0, 1], [2, 3], [4, 5]], [[0, 0], [0, 0], [0, 0]])
    assert graph.scores.dtype == np.float64


# the axes


def test_an_axis_merges_each_group_of_intervals() -> None:
    axis = PairAxis("age", "continuous", [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)])
    assert axis.merged([0, 1, 3]).x_vals == [(0.0, 1.0), (1.0, 3.0), (3.0, 4.0)]


@pytest.mark.parametrize(
    ("feature_type", "text_type", "simplifiable"),
    [("continuous", "continuous", True), ("nominal", "categorical", False), ("categorical", "categorical", False)],
)
def test_an_axis_names_its_type_and_says_whether_it_merges(
    feature_type: str,
    text_type: str,
    simplifiable: bool,  # ruff: ignore[boolean-annotated-positional-parameter] -- a parameter of the table of cases
) -> None:
    axis = PairAxis("x", feature_type, ["a"])
    assert (axis.text_type, axis.simplifiable) == (text_type, simplifiable)


# simplify


def test_simplify_merges_neighbouring_rows_of_a_continuous_feature() -> None:
    simplified = small_graph().simplify(0.05)
    # the range is 3, so the threshold is 0.15: the first two rows merge, and the categories never merge
    assert simplified.row.x_vals == [(0.0, 2.0), (2.0, 3.0)]
    assert simplified.column.x_vals == ["red", "blue"]
    assert simplified.scores.tolist() == [[0.0, 1.0], [2.0, -1.0]]
    # the largest standard deviation of each merged cell
    assert simplified.stds.tolist() == [[0.3, 0.2], [0.1, 0.1]]


def test_simplify_merges_neighbouring_columns_of_a_continuous_feature() -> None:
    columns = PairAxis("weight", "continuous", [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)])
    rows = PairAxis("color", "nominal", ["red", "blue"])
    graph = PairGraph(
        "color & weight",
        rows,
        columns,
        [[0.0, 0.05, 3.0], [1.0, 1.0, -1.0]],
        [[0.1, 0.3, 0.1], [0.2, 0.1, 0.1]],
    )
    simplified = graph.simplify(0.05)
    assert simplified.row.x_vals == ["red", "blue"]
    assert simplified.column.x_vals == [(0.0, 2.0), (2.0, 3.0)]
    assert simplified.scores.tolist() == [[0.0, 3.0], [1.0, -1.0]]
    assert simplified.stds.tolist() == [[0.3, 0.1], [0.2, 0.1]]


def test_simplify_merges_a_multiclass_row_only_if_every_class_changes_little() -> None:
    graph = small_graph(("a", "b"))
    assert graph.simplify(0.0).scores.shape == (3, 2, 2)
    assert graph.simplify(0.05).row.x_vals == [(0.0, 2.0), (2.0, 3.0)]
    # the second class changes as little as the first one, so the threshold decides alike
    assert graph.simplify(0.01).row.x_vals == ROW.x_vals


def test_simplify_at_zero_keeps_every_bin_that_differs() -> None:
    assert small_graph().simplify(0.0).row.x_vals == ROW.x_vals


def test_simplify_rejects_a_term_of_two_categorical_features() -> None:
    graph = PairGraph("color & shape", COLUMN, PairAxis("shape", "nominal", ["o", "x"]), np.eye(2), np.eye(2))
    assert not graph.simplifiable
    with pytest.raises(InvalidOptionError, match="nominal"):
        graph.simplify(0.1)


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_simplify_rejects_a_share_outside_the_unit_interval(bad: float) -> None:
    with pytest.raises(OptionRangeError, match="between 0 and 1"):
        small_graph().simplify(bad)


@given(
    hypothesis_numpy.arrays(np.float64, (5, 4), elements=st.floats(-10, 10)),
    st.floats(0, 1),
)
def test_each_merged_cell_shows_a_score_within_two_thresholds_of_each_cell_that_it_covers(
    scores: np.ndarray,
    share: float,
) -> None:
    edges = [(float(position), float(position + 1)) for position in range(5)]
    graph = PairGraph(
        "a & b",
        PairAxis("a", "continuous", edges),
        PairAxis("b", "continuous", edges[:4]),
        scores,
        np.zeros_like(scores),
    )
    simplified = graph.simplify(share)
    threshold = float(np.ptp(scores)) * share
    row_groups = [bin_of(simplified.row, low) for low, _ in edges]
    column_groups = [bin_of(simplified.column, low) for low, _ in edges[:4]]
    for (row, row_group), (column, column_group) in itertools.product(
        enumerate(row_groups),
        enumerate(column_groups),
    ):
        shown = simplified.scores[row_group, column_group]
        assert abs(scores[row, column] - shown) <= 2 * threshold + 1e-9


# series


def test_series_of_one_output_is_the_whole_table() -> None:
    (series,) = small_graph().series()
    assert series.label is None
    assert series.scores.tolist() == small_graph().scores.tolist()


def test_series_of_a_multiclass_graph_has_one_table_per_class() -> None:
    first, second = small_graph(("a", "b")).series()
    assert (first.label, second.label) == ("a", "b")
    assert second.scores.tolist() == (-small_graph().scores).tolist()
    assert second.stds.tolist() == small_graph().stds.tolist()


# text


BODY = (
    "Term Name: age & color\n"
    "Row Feature Name: age\n"
    "Row Feature Type: continuous\n"
    "Column Feature Name: color\n"
    "Column Feature Type: categorical\n"
    'Columns: ["red", "blue"]\n'
    'Means: {"(0.0, 1.0)": [0.0, 1.0], "(1.0, 2.0)": [0.05, 1.0], "(2.0, 3.0)": [2.0, -1.0]}\n'
)


def test_the_body_text_writes_one_row_of_columns_for_each_row_bin() -> None:
    text = small_graph().to_body_text(
        x_axis_precision=None,
        y_axis_precision=2,
        confidence_bounds=False,
        confidence_level=0.95,
    )
    assert text == BODY


def test_the_body_text_writes_the_bounds_of_each_cell() -> None:
    text = small_graph().to_body_text(
        x_axis_precision=0,
        y_axis_precision=1,
        confidence_bounds=True,
        confidence_level=0.5,
    )
    assert '"(0.0, 1.0)": [-0.1, 0.9]' in text.splitlines()[-2]
    assert text.splitlines()[-2].startswith("Lower Bounds (50%-Confidence Interval): ")
    assert text.splitlines()[-1].startswith("Upper Bounds (50%-Confidence Interval): ")


def test_the_body_text_of_a_multiclass_graph_starts_each_class_with_its_line() -> None:
    text = small_graph(("a", "b")).to_body_text(
        x_axis_precision=None,
        y_axis_precision=2,
        confidence_bounds=False,
        confidence_level=0.95,
    )
    assert text.splitlines()[6:] == [
        "Class: a",
        'Means: {"(0.0, 1.0)": [0.0, 1.0], "(1.0, 2.0)": [0.05, 1.0], "(2.0, 3.0)": [2.0, -1.0]}',
        "Class: b",
        'Means: {"(0.0, 1.0)": [-0.0, -1.0], "(1.0, 2.0)": [-0.05, -1.0], "(2.0, 3.0)": [-2.0, 1.0]}',
    ]


def test_to_text_starts_with_the_description_of_a_pair_term() -> None:
    text = small_graph().to_text()
    assert text.startswith("This graph represents a pair term")
    assert "multiclass" not in text
    assert "The model is a multiclass classifier" in small_graph(("a", "b")).to_text()


def test_to_text_without_the_description_is_the_body() -> None:
    options = PairTextOptions(include_description=False, y_axis_precision=2, confidence_bounds=False)
    assert small_graph().to_text(options) == BODY


def test_to_text_finds_the_precision_of_the_scores_from_their_range() -> None:
    options = PairTextOptions(include_description=False, confidence_bounds=False)
    assert "[0.05, 1.0]" in small_graph().to_text(options)


def test_the_default_budget_of_a_pair_term_is_larger_than_that_of_a_feature() -> None:
    assert PairTextOptions().max_tokens == PAIR_MAX_TOKENS > 3000


def test_to_text_renders_the_graph_that_fits_the_budget() -> None:
    rendered: list[PairGraph] = []
    text = small_graph().to_text(
        PairTextOptions(confidence_bounds=False),
        check_budget=checker("over", "ok"),
        on_render=rendered.append,
    )
    (graph,) = rendered
    # the first level keeps every row; the next level merges the first two rows
    assert graph.row.x_vals == [(0.0, 2.0), (2.0, 3.0)]
    assert '"(0.0, 2.0)"' in text


def test_to_text_of_a_term_of_two_categorical_features_is_not_simplified() -> None:
    graph = PairGraph("color & shape", COLUMN, PairAxis("shape", "nominal", ["o", "x"]), np.eye(2), np.eye(2))
    with pytest.raises(EBMGraphTokenLimitError, match="RemoveTerms") as raised:
        graph.to_text(check_budget=checker("over"))
    assert "of 2 by 2 bins" in str(raised.value)


def test_to_text_gives_the_fix_steps_when_the_term_cannot_fit() -> None:
    with pytest.raises(EBMGraphSimplificationError) as raised:
        small_graph().to_text(check_budget=checker("over"))
    message = str(raised.value)
    for step in ("max_tokens", "confidence_bounds=False", "max_interaction_bins", "RemoveTerms(['age & color'])"):
        assert step in message


def _ramp() -> PairGraph:
    """Make a term of 100 rows whose scores go up by 1 % of their range at each row.

    Returns
    -------
    PairGraph
        The term. Each higher level of the simplification of 1 % merges more rows.

    """
    rows = PairAxis("age", "continuous", [(float(row), float(row + 1)) for row in range(101)])
    scores = np.repeat(np.arange(101.0)[:, None], 2, axis=1)
    return PairGraph("age & color", rows, COLUMN, scores, np.zeros_like(scores))


@pytest.mark.parametrize(("texts_over_budget", "share"), [(10, None), (11, "22%"), (30, "60%")])
def test_to_text_says_when_the_bins_merge_further_than_those_of_a_feature(
    texts_over_budget: int,
    share: str | None,
) -> None:
    """Bug: a pair term of 62 by 50 bins got no text at all, because its bins merged by 10 % at most."""
    graph = _ramp()
    statuses: list[Status] = [*(["over"] * texts_over_budget), "ok"]
    text = graph.to_text(PairTextOptions(), check_budget=checker(*statuses))
    assert text.startswith("To keep this text short") == (share is not None)
    if share is not None:
        assert f"by up to {share} of the range of the scores" in text
        assert "This graph represents a pair term" in text
    parsed = PairGraph.from_text(text)
    # the bound that the note gives holds for each row
    starts = [float(x_val[0]) for x_val in parsed.row.x_vals]
    shown = np.array(parsed.scores)[np.searchsorted(starts, np.arange(101), side="right") - 1, 0]
    assert np.abs(shown - np.arange(101)).max() <= 2 * texts_over_budget


def test_to_text_warns_about_a_text_above_the_budget() -> None:
    with pytest.warns(UserWarning, match="pair term age & color"):
        small_graph().to_text(check_budget=checker("warn"))


def test_to_text_without_a_check_writes_the_full_graph() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        text = small_graph().to_text(PairTextOptions(max_tokens=1))
    assert '"(1.0, 2.0)"' in text


# from_text


@pytest.mark.parametrize("classes", [(), ("a", "b")])
def test_from_text_reads_back_the_graph_that_to_text_writes(classes: tuple[str, ...]) -> None:
    graph = small_graph(classes)
    parsed = PairGraph.from_text(graph.to_text(PairTextOptions(y_axis_precision=6)))
    assert parsed.term_name == graph.term_name
    assert (parsed.row, parsed.column) == (graph.row, graph.column)
    assert parsed.scores == pytest.approx(graph.scores)
    assert parsed.stds == pytest.approx(graph.stds, abs=1e-5)
    assert list(parsed.classes) == list(classes)


def test_from_text_reads_a_fitted_pair_term_back(mixed_pair_model: tuple[FittedModel, PandasFrame]) -> None:
    ebm, _ = mixed_pair_model
    graph = PairGraph.from_ebm(ebm, "a & c", use_feature_bounds=False)
    parsed = PairGraph.from_text(graph.to_text(PairTextOptions(y_axis_precision=8)))
    assert parsed.row.x_vals == graph.row.x_vals
    assert parsed.scores == pytest.approx(graph.scores, abs=1e-8)


def test_from_ebm_does_not_change_the_model(partial_models: PartialModels) -> None:
    ebm, _ = partial_models["multiclass", "interaction"]
    before = copy.deepcopy(ebm.term_scores_)
    PairGraph.from_ebm(ebm, "a & b", Normalization.Z_SCORE)
    assert all(itertools.starmap(np.array_equal, zip(before, ebm.term_scores_, strict=True)))


def test_infinite_ends_survive_the_text() -> None:
    row = PairAxis("age", "continuous", [(-INF, 1.0), (1.0, INF)])
    graph = PairGraph("age & color", row, COLUMN, np.arange(4.0).reshape(2, 2), np.ones((2, 2)))
    assert PairGraph.from_text(graph.to_text()).row.x_vals == row.x_vals


def test_to_text_compiles_no_code_at_each_call(monkeypatch: pytest.MonkeyPatch) -> None:
    # beartype compiled a new wrapper for a typed helper that to_text defined at each call
    graph = small_graph()
    assert compile_calls_of_a_second_call(lambda: graph.to_text(check_budget=checker("ok")), monkeypatch) == 0
