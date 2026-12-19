"""Tests for the conversation about one graph: its text, its description and the retry of a cut-off reply.

The tests of ``describe_graph`` and ``describe_ebm`` in ``test_descriptors.py`` run the conversation through the public
functions. The tests below call its parts directly.
"""

import attrs
import numpy as np
import pytest
from baml_bridge.errors import BamlError

import baml_sdk
from ebaml.core.ebm_classes import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from ebaml.core.exceptions import EBMGraphSimplificationError, EBMGraphTokenLimitError
from ebaml.graphs.ebm_graph import EBMGraph
from ebaml.graphs.pair_graph import PairGraph, PairTextOptions
from ebaml.graphs.token_budget import check_token_budget
from ebaml.llm import graph_conversation
from ebaml.llm.options import GraphOptions
from tests.unit.ebaml.conftest import PARTIAL_KINDS, PandasFrame


def _finish_error_of(class_name: str, reason: str) -> BamlError:
    value = baml_sdk.ai.errors.FinishReasonError(provider="p", finish_reason=reason, raw_output="")
    return BamlError(value, class_name=class_name)


FINISH_CLASS = "ai.errors.FinishReasonError"
MAX_TOKENS = "MaxTokens"


@pytest.mark.parametrize(
    ("class_name", "reason", "expected"),
    [
        (FINISH_CLASS, MAX_TOKENS, True),
        (FINISH_CLASS, "Refused", False),
        (FINISH_CLASS, "Complete", False),  # sorts before the reason
        (FINISH_CLASS, "ToolUse", False),  # sorts after the reason
        ("ai.errors.A", MAX_TOKENS, False),  # sorts before the class name
        ("ai.errors.Z", MAX_TOKENS, False),  # sorts after the class name
    ],
)
def test_is_truncated(class_name: str, reason: str, *, expected: bool) -> None:
    assert graph_conversation.is_truncated(_finish_error_of(class_name, reason)) is expected


type PartialModels = dict[
    tuple[str, str],
    tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, PandasFrame],
]

PAIR_NAME = "a & b"


def same_pair(first: EBMGraph | PairGraph, second: PairGraph) -> bool:
    # a PairGraph holds numpy arrays, so attrs equality cannot compare two graphs
    assert isinstance(first, PairGraph)
    return (
        (first.term_name, first.row, first.column, first.classes)
        == (
            second.term_name,
            second.row,
            second.column,
            second.classes,
        )
        and np.array_equal(first.scores, second.scores)
        and np.array_equal(first.stds, second.stds)
    )


def pair_model(
    partial_models: PartialModels,
    kind: str = "binary",
) -> ExplainableBoostingClassifier | ExplainableBoostingRegressor:
    ebm = partial_models[kind, "interaction"][0]
    assert PAIR_NAME in ebm.term_names_
    return ebm


@pytest.mark.parametrize("kind", PARTIAL_KINDS)
def test_render_pair_graph_renders_the_table_with_the_options_of_the_call(
    partial_models: PartialModels,
    kind: str,
) -> None:
    ebm = pair_model(partial_models, kind)
    options = GraphOptions(x_axis_precision=2, y_axis_precision=3, confidence_level=0.9, pair_max_tokens=9000)
    rendered = graph_conversation.render_pair_graph(ebm, PAIR_NAME, options, None)
    graph = PairGraph.from_ebm(ebm, PAIR_NAME)
    expected = graph.to_text(
        PairTextOptions(x_axis_precision=2, y_axis_precision=3, confidence_level=0.9, max_tokens=9000),
        check_budget=check_token_budget,
    )
    assert rendered.text == expected
    assert same_pair(rendered.extracted, graph)
    # the table of the text has the bins of the graph that the text renders, rounded to two decimals
    read = PairGraph.from_text(rendered.text)
    assert np.shape(read.scores) == np.shape(rendered.shown.scores)


def test_render_pair_graph_reads_the_budget_of_a_pair_term(partial_models: PartialModels) -> None:
    ebm = pair_model(partial_models)
    # max_tokens is the budget of a feature; a pair term reads pair_max_tokens only
    graph_conversation.render_pair_graph(ebm, PAIR_NAME, GraphOptions(max_tokens=1), None)
    with pytest.raises((EBMGraphSimplificationError, EBMGraphTokenLimitError)):
        graph_conversation.render_pair_graph(
            ebm,
            PAIR_NAME,
            GraphOptions(pair_max_tokens=1, overbudget_percent=0),
            None,
        )


def test_render_pair_graph_passes_the_other_options_to_the_graph(partial_models: PartialModels) -> None:
    ebm = pair_model(partial_models, "multiclass")
    options = GraphOptions(
        normalization="min_max",
        use_feature_bounds=False,
        classes=["high"],
        include_description=False,
        confidence_bounds=False,
    )
    rendered = graph_conversation.render_pair_graph(ebm, PAIR_NAME, options, None)
    assert same_pair(
        rendered.extracted,
        PairGraph.from_ebm(ebm, PAIR_NAME, "min_max", use_feature_bounds=False, classes=["high"]),
    )
    assert rendered.text.startswith("Term Name: ")
    assert "Bounds" not in rendered.text


def test_a_main_effect_renders_the_graph_of_its_feature(partial_models: PartialModels) -> None:
    ebm = pair_model(partial_models)
    subject = graph_conversation.MainEffect(1, ["a & b"])
    options = GraphOptions(max_tokens=20_000)
    rendered = subject.render(ebm, options, None)
    assert rendered.text == graph_conversation.render_graph(ebm, 1, options, None).text
    assert isinstance(rendered.extracted, EBMGraph)
    assert rendered.extracted.feature_name == "b"
    assert subject.label(ebm) == "b"
    assert subject.arguments() == graph_conversation.SubjectArguments(pair_term=False, pair_terms=["a & b"])
    assert subject.with_budget(options, 700) == attrs.evolve(options, max_tokens=700, overbudget_percent=0)


def test_a_pair_term_renders_the_table_of_its_term(partial_models: PartialModels) -> None:
    ebm = pair_model(partial_models)
    subject = graph_conversation.PairTerm(PAIR_NAME)
    options = GraphOptions()
    rendered = subject.render(ebm, options, None)
    expected = graph_conversation.render_pair_graph(ebm, PAIR_NAME, options, None)
    assert rendered.text == expected.text
    assert same_pair(rendered.extracted, expected.extracted)
    assert subject.label(ebm) == PAIR_NAME
    assert subject.arguments() == graph_conversation.SubjectArguments(pair_term=True, pair_terms=[])
    assert subject.with_budget(options, 700) == attrs.evolve(options, pair_max_tokens=700, overbudget_percent=0)
