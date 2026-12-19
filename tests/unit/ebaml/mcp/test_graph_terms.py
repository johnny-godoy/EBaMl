"""Tests of the terms whose graph an MCP tool reads, draws or describes."""

import asyncio
from typing import Any

import pytest

from ebaml.core.custom_types import Normalization
from ebaml.core.ebm_classes import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from ebaml.core.exceptions import InvalidInstanceError, UnsupportedModelError
from ebaml.graphs.ebm_graph import EBMGraph
from ebaml.graphs.pair_graph import PairGraph, PairTextOptions
from ebaml.graphs.token_budget import check_token_budget
from ebaml.llm.options import GraphOptions, ModelOptions
from ebaml.llm.requests import DescribeGraphRequest, DescribePairGraphRequest
from ebaml.mcp import graph_terms
from ebaml.mcp.graph_terms import FeatureTerm, PairTermGraph, graph_term
from tests.unit.ebaml.conftest import fake_model

LLM = ModelOptions(provider="ollama", model="llama3")


def test_a_feature_name_finds_the_main_effect_and_a_pair_name_finds_the_pair_term(
    interaction_ebm: ExplainableBoostingClassifier,
) -> None:
    assert graph_term(interaction_ebm, "q") == FeatureTerm(1)
    assert graph_term(interaction_ebm, "p & q") == PairTermGraph("p & q")


def test_a_pair_term_whose_scores_are_all_zero_is_still_found(
    zero_pair_models: dict[str, tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, Any]],
) -> None:
    ebm, _ = zero_pair_models["binary"]
    (term,) = [name for name in ebm.term_names_ if " & " in name]
    assert graph_term(ebm, term) == PairTermGraph(term)


def test_an_unknown_name_lists_the_features_and_the_pair_terms(interaction_ebm: ExplainableBoostingClassifier) -> None:
    with pytest.raises(
        InvalidInstanceError,
        match=r"no feature or pair term 'q & p'\. The features are \['p', 'q'\], and the pair terms are \['p & q'\]\.",
    ):
        graph_term(interaction_ebm, "q & p")


def test_a_model_with_a_term_of_three_features_is_rejected_before_the_lookup() -> None:
    ebm = fake_model(
        feature_names_in_=["a", "b", "c"],
        term_names_=["a", "a & b & c"],
        term_features_=[(0,), (0, 1, 2)],
    )
    with pytest.raises(UnsupportedModelError, match="terms of one or two features"):
        graph_term(ebm, "a")


def test_the_text_of_each_term_reads_its_own_budget(interaction_ebm: ExplainableBoostingClassifier) -> None:
    options = GraphOptions(max_tokens=700, pair_max_tokens=1000)
    feature_text = FeatureTerm(0).text(interaction_ebm, options)
    pair_text = PairTermGraph("p & q").text(interaction_ebm, options)
    assert feature_text == EBMGraph.from_ebm(interaction_ebm, 0).to_text(
        max_tokens=700,
        check_budget=check_token_budget,
    )
    assert pair_text == PairGraph.from_ebm(interaction_ebm, "p & q").to_text(
        PairTextOptions(max_tokens=1000),
        check_budget=check_token_budget,
    )


def test_the_image_of_a_feature_and_of_a_pair_term_follow_the_normalization(
    interaction_ebm: ExplainableBoostingClassifier,
) -> None:
    for term in (FeatureTerm(0), PairTermGraph("p & q")):
        plain = term.png(interaction_ebm, Normalization.NONE)
        assert plain.startswith(b"\x89PNG")
        assert plain != term.png(interaction_ebm, Normalization.MIN_MAX)


def test_only_a_main_effect_names_the_pair_terms_that_its_graph_hides(
    interaction_ebm: ExplainableBoostingClassifier,
    zero_pair_models: dict[str, tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, Any]],
) -> None:
    assert FeatureTerm(0).hidden_pair_terms(interaction_ebm) == ["p & q"]
    assert PairTermGraph("p & q").hidden_pair_terms(interaction_ebm) == []
    # a pair term whose scores are all zero changes nothing, so the graph of the feature hides nothing
    zero_model, _ = zero_pair_models["binary"]
    assert FeatureTerm(0).hidden_pair_terms(zero_model) == []


def test_each_term_asks_for_its_own_description(
    monkeypatch: pytest.MonkeyPatch,
    interaction_ebm: ExplainableBoostingClassifier,
) -> None:
    requests: list[DescribeGraphRequest | DescribePairGraphRequest] = []

    async def describe(request: DescribeGraphRequest | DescribePairGraphRequest) -> str:
        requests.append(request)
        await asyncio.sleep(0)
        return f"words {len(requests)}"

    monkeypatch.setattr(graph_terms, "describe_graph_async", describe)
    monkeypatch.setattr(graph_terms, "describe_pair_graph_async", describe)
    graph = GraphOptions(max_tokens=900)
    assert asyncio.run(FeatureTerm(1).describe(interaction_ebm, LLM, graph)) == "words 1"
    assert asyncio.run(PairTermGraph("p & q").describe(interaction_ebm, LLM, graph)) == "words 2"
    feature_request, pair_request = requests
    assert isinstance(feature_request, DescribeGraphRequest)
    assert (feature_request.feature_index, feature_request.graph, feature_request.model) == (1, graph, LLM)
    assert isinstance(pair_request, DescribePairGraphRequest)
    assert (pair_request.term_name, pair_request.graph, pair_request.model) == ("p & q", graph, LLM)
