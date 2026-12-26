"""Tests of the MCP server, through an in-memory client session of the SDK."""

import ast
import asyncio
import base64
import itertools
import shutil
import socket
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anyio
import msgspec
import pytest
import skops.io
import structlog
from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer
from mcp_types import ImageContent, TextContent, TextResourceContents

from ebaml.core.custom_types import JSONValue
from ebaml.core.ebm_classes import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from ebaml.core.exceptions import DataFileError, HistoryError, RateLimitedError
from ebaml.graphs.ebm_graph import EBMGraph
from ebaml.graphs.graph_image import GraphImageOptions, graph_png
from ebaml.graphs.model_kinds import model_kind
from ebaml.llm.ebm_description import EBMDescription, TermFailure
from ebaml.llm.options import GraphOptions, ModelOptions
from ebaml.llm.requests import DescribeEBMRequest, DescribeGraphRequest
from ebaml.mcp import graph_terms as graph_terms_module
from ebaml.mcp import llm_tools as llm_tools_module
from ebaml.mcp import model_store
from ebaml.mcp import server as server_module
from ebaml.mcp.explain_tools import CostStrategyName
from ebaml.mcp.model_store import ModelStore
from ebaml.mcp.server import create_server, main
from tests.unit.ebaml.conftest import (
    PARTIAL_CASES,
    PARTIAL_KINDS,
    REMOVED_FEATURE,
    FittedClassifier,
    as_frame,
    awaiting,
    instance_of,
    returning,
    save_model,
)

pytestmark = [pytest.mark.anyio, pytest.mark.usefixtures("reset_structlog")]

SNAPSHOT = Path(__file__).parent / "tool_schemas.json"
EDIT_TOOL_NAMES = {
    "list_bins",
    "preview_edit",
    "apply_edit",
    "undo_edit",
    "redo_edit",
    "checkout_edit",
    "list_edits",
    "check_constraints",
    "get_edit_effect",
    "get_affected_profile",
}
LOW_BINS: dict[str, object] = {
    "kind": "Shift",
    "feature": "a",
    "selection": {"kind": "Bins", "first": 0, "last": 1},
    "delta": 0.5,
}


async def _call(server: MCPServer, name: str, arguments: dict[str, object] | None = None) -> tuple[bool, str]:
    async with Client(server) as session:
        result = await session.call_tool(name, arguments or {})
    (content,) = result.content
    assert isinstance(content, TextContent)
    return result.is_error, content.text


@pytest.fixture
def binary_server(continuous_ebm: FittedClassifier) -> MCPServer:
    ebm, data = continuous_ebm
    return create_server(ModelStore(ebm=ebm, data=as_frame(data)))


async def test_summary_of_a_binary_classifier(binary_server: MCPServer) -> None:
    is_error, text = await _call(binary_server, "get_model_summary")
    summary = msgspec.json.decode(text)
    assert not is_error
    assert summary["kind"] == "BinaryClassifier"
    assert summary["classes"] == [0, 1]
    assert summary["feature_count"] == 3
    assert (summary["pair_terms"], summary["zero_pair_terms"]) == ([], [])


async def test_features_are_sorted_by_importance(binary_server: MCPServer) -> None:
    _, text = await _call(binary_server, "list_features")
    features = msgspec.json.decode(text)["features"]
    importances = [feature["importance"] for feature in features]
    assert importances == sorted(importances, reverse=True)
    assert {feature["name"] for feature in features} == {"a", "b", "c"}
    assert features[0]["name"] == "a"


async def test_get_graph_returns_the_graph_text(binary_server: MCPServer) -> None:
    is_error, text = await _call(binary_server, "get_graph", {"term": "a"})
    assert not is_error
    assert "a" in text
    assert "min_max" not in text


async def test_get_graph_with_an_unknown_term_is_a_tool_error(binary_server: MCPServer) -> None:
    is_error, text = await _call(binary_server, "get_graph", {"term": "zzz"})
    assert is_error
    assert "no feature or pair term 'zzz'" in text


async def test_the_tool_counts_rows_only_with_data(continuous_ebm: FittedClassifier) -> None:
    ebm, data = continuous_ebm
    arguments: dict[str, object] = {"conditions": [{"feature": "c", "operator": "equals", "value": "x"}]}
    is_error, text = await _call(create_server(ModelStore(ebm=ebm, data=as_frame(data))), "get_row_counts", arguments)
    assert not is_error, text
    assert msgspec.json.decode(text)["group"]["row_count"] == (data["c"] == "x").sum()
    is_error, text = await _call(create_server(ModelStore(ebm=ebm)), "get_row_counts", arguments)
    assert is_error
    assert "--data" in text


async def test_graph_resource_matches_the_default_tool(binary_server: MCPServer) -> None:
    async with Client(binary_server) as session:
        resource = await session.read_resource("ebm://graphs/a")
    (content,) = resource.contents
    assert isinstance(content, TextResourceContents)
    _, text = await _call(binary_server, "get_graph", {"term": "a"})
    assert content.text == text


async def test_explain_prediction_by_instance_and_by_row(
    continuous_ebm: FittedClassifier,
) -> None:
    ebm, data = continuous_ebm
    server = create_server(ModelStore(ebm=ebm, data=as_frame(data)))
    instance = {key: (value.item() if hasattr(value, "item") else value) for key, value in instance_of(data, 0).items()}
    _, by_instance = await _call(server, "explain_prediction", {"instance": instance})
    _, by_row = await _call(server, "explain_prediction", {"row": 0})
    assert msgspec.json.decode(by_instance) == msgspec.json.decode(by_row)
    result = msgspec.json.decode(by_row)
    assert set(result) == {"facts", "texts", "session"}
    assert result["session"] == {"revision": "original", "head": "original", "edit_count": 0}
    assert result["facts"]["prediction"]["decision"] in {0, 1}
    assert set(result["texts"]) == {"prediction", "counterfactual", "sufficient_reason", "completions"}


async def test_explain_prediction_errors_are_tool_errors(binary_server: MCPServer) -> None:
    both = await _call(binary_server, "explain_prediction", {"row": 0, "instance": {"a": 1}})
    none = await _call(binary_server, "explain_prediction")
    missing_row = await _call(binary_server, "explain_prediction", {"row": 100_000})
    assert both == (True, both[1])
    assert "exactly one" in both[1]
    assert none[0]
    assert "does not exist" in missing_row[1]


async def test_explain_prediction_of_a_regressor_gives_the_facts(regression_ebm: ExplainableBoostingRegressor) -> None:
    server = create_server(ModelStore(ebm=regression_ebm))
    is_error, text = await _call(server, "explain_prediction", {"instance": {"a": 0.5, "c": "x"}})
    assert not is_error
    assert msgspec.json.decode(text)["facts"]["prediction"]["output_kind"] == "value"


async def test_explain_prediction_of_a_multiclass_classifier_gives_the_facts(
    multiclass_ebm: ExplainableBoostingClassifier,
) -> None:
    server = create_server(ModelStore(ebm=multiclass_ebm))
    is_error, text = await _call(server, "explain_prediction", {"instance": {"a": 2.0, "c": "x"}})
    assert not is_error
    assert msgspec.json.decode(text)["facts"]["prediction"]["output_kind"] == "class_probability"


async def test_summary_of_a_regressor_and_a_multiclass_classifier(
    regression_ebm: ExplainableBoostingRegressor,
    multiclass_ebm: ExplainableBoostingClassifier,
) -> None:
    regressor = msgspec.json.decode(
        (await _call(create_server(ModelStore(ebm=regression_ebm)), "get_model_summary"))[1],
    )
    multiclass = msgspec.json.decode(
        (await _call(create_server(ModelStore(ebm=multiclass_ebm)), "get_model_summary"))[1],
    )
    assert regressor["kind"] == "Regressor"
    assert regressor["classes"] == []
    assert multiclass["kind"] == "MulticlassClassifier"
    assert sorted(multiclass["classes"]) == ["high", "low", "mid"]
    assert len(multiclass["intercept"]) == 3


async def test_features_and_graphs_of_a_regressor(regression_ebm: ExplainableBoostingRegressor) -> None:
    server = create_server(ModelStore(ebm=regression_ebm))
    features = msgspec.json.decode((await _call(server, "list_features"))[1])["features"]
    is_error, graph = await _call(server, "get_graph", {"term": "a"})
    assert {feature["name"]: feature["type"] for feature in features} == {"a": "continuous", "c": "nominal"}
    assert features[0]["name"] == "a"
    assert not is_error
    assert "Feature Name: a" in graph


async def test_features_and_graphs_of_a_multiclass_classifier(multiclass_ebm: ExplainableBoostingClassifier) -> None:
    server = create_server(ModelStore(ebm=multiclass_ebm))
    features = msgspec.json.decode((await _call(server, "list_features"))[1])["features"]
    is_error, graph = await _call(server, "get_graph", {"term": "c"})
    assert {feature["name"] for feature in features} == {"a", "c"}
    assert not is_error
    assert "Feature Name: c" in graph
    for label in ("low", "mid", "high"):
        assert label in graph


async def test_an_agent_finds_a_pair_term_and_reads_its_table_and_its_heat_map(
    interaction_ebm: ExplainableBoostingClassifier,
) -> None:
    server = create_server(ModelStore(ebm=interaction_ebm))
    summary = msgspec.json.decode((await _call(server, "get_model_summary"))[1])
    listing = msgspec.json.decode((await _call(server, "list_features"))[1])
    is_error, table = await _call(server, "get_graph", {"term": "p & q"})
    assert (summary["pair_terms"], summary["feature_count"]) == (["p & q"], 2)
    assert {feature["name"] for feature in listing["features"]} == {"p", "q"}
    assert [(pair_term["name"], pair_term["features"]) for pair_term in listing["pair_terms"]] == [
        ("p & q", ["p", "q"]),
    ]
    assert not is_error
    assert "Term Name: p & q" in table
    image_error, contents = await _call_contents(server, "get_graph_image", {"term": "p & q"})
    assert not image_error
    assert isinstance(contents[1], ImageContent)


def _described_text(result: tuple[bool, str]) -> str:
    is_error, output = result
    assert not is_error
    text: str = msgspec.json.decode(output)["text"]
    return text


async def test_llm_tools_exist_only_with_an_llm_and_call_the_llm_tools(
    continuous_ebm: FittedClassifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ebm, _ = continuous_ebm

    def fake_describe_graph(_store: ModelStore, _llm: ModelOptions, term: str, graph: GraphOptions) -> str:
        return f"graph {term} in {graph.mode} mode, fallback {graph.vision_fallback}"

    def fake_describe_model(
        _store: ModelStore,
        _llm: ModelOptions,
        graph: GraphOptions,
        *,
        describe_pairs: bool,
    ) -> llm_tools_module.ModelDescription:
        pairs = ", pairs" if describe_pairs else ""
        return llm_tools_module.ModelDescription(
            f"model text in {graph.mode} mode, fallback {graph.vision_fallback}{pairs}",
            [],
            [],
        )

    monkeypatch.setattr(server_module.llm_tools, "describe_graph", awaiting(fake_describe_graph))
    monkeypatch.setattr(server_module.llm_tools, "describe_model", awaiting(fake_describe_model))
    options = ModelOptions(provider="ollama", model="llama3")
    names = {}
    for label, llm in (("without", None), ("with", options)):
        async with Client(create_server(ModelStore(ebm=ebm), llm)) as session:
            names[label] = {tool.name for tool in (await session.list_tools()).tools}
    assert names["with"] - names["without"] == {"describe_graph", "describe_model", "propose_difficulties"}
    server = create_server(ModelStore(ebm=ebm), options)
    assert await _call(server, "describe_graph", {"term": "a"}) == (False, "graph a in text mode, fallback raise")
    assert _described_text(await _call(server, "describe_model")) == "model text in text mode, fallback raise"
    vision: dict[str, object] = {"mode": "vision", "vision_fallback": "text"}
    assert await _call(server, "describe_graph", {"term": "a", **vision}) == (
        False,
        "graph a in vision mode, fallback text",
    )
    assert _described_text(await _call(server, "describe_model", vision)) == "model text in vision mode, fallback text"
    assert _described_text(await _call(server, "describe_model", {"describe_pairs": True})) == (
        "model text in text mode, fallback raise, pairs"
    )


async def test_two_llm_tool_calls_run_at_the_same_time(
    continuous_ebm: FittedClassifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # each fake waits until both calls have started, so a server that ran the calls one after the other would hang
    started: list[int] = []
    both_started = anyio.Event()

    async def fake_describe_graph_async(request: DescribeGraphRequest) -> str:
        started.append(request.feature_index)
        if len(started) == 2:
            both_started.set()
        with anyio.fail_after(10):
            await both_started.wait()
        return f"feature {request.feature_index}"

    monkeypatch.setattr(graph_terms_module, "describe_graph_async", fake_describe_graph_async)
    server = create_server(ModelStore(ebm=continuous_ebm[0]), ModelOptions(provider="ollama", model="llama3"))
    texts: dict[str, str] = {}

    async with Client(server) as session:

        async def call(feature: str) -> None:
            result = await session.call_tool("describe_graph", {"term": feature})
            content = result.content[0]
            assert isinstance(content, TextContent)
            texts[feature] = content.text

        async with anyio.create_task_group() as group:
            group.start_soon(call, "a")
            group.start_soon(call, "b")
    assert texts == {"a": "feature 0", "b": "feature 1"}


async def test_explain_prediction_takes_the_recourse_arguments(binary_server: MCPServer) -> None:
    arguments: dict[str, object] = {
        "row": 0,
        "immutable": ["a"],
        "allowed": {"c": {"levels": ["x", "y"]}},
        "missing_codes": {"b": [-9]},
        "difficulty": {"b": 3.0},
        "cost_strategy": "data",
        "max_changes": 2,
        "plans": 2,
        "min_support": 0.0,
        "accepted_by_bags": True,
    }
    is_error, text = await _call(binary_server, "explain_prediction", arguments)
    assert not is_error
    facts = msgspec.json.decode(text)["facts"]
    assert facts["recourse"]["immutable"] == ["a"]
    assert facts["recourse"]["missing_codes"] == {"b": [-9]}
    assert facts["recourse"]["accepted_by_bags"]
    assert facts["min_support"] == pytest.approx(0.0)
    assert all(change["feature"] != "a" for plan in facts["counterfactuals"] for change in plan["changes"])
    assert all(len(plan["changes"]) <= 2 for plan in facts["counterfactuals"])
    counterfactual = msgspec.json.decode(msgspec.json.decode(text)["texts"]["counterfactual"])
    assert counterfactual["costs_of_the_changes"].endswith("that the user gave")


async def test_propose_difficulties_returns_the_advice_of_the_llm(
    continuous_ebm: FittedClassifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ebm, _ = continuous_ebm
    advice = llm_tools_module.DifficultyAdvice([], {"a": 0.5}, CostStrategyName.UNIT)
    monkeypatch.setattr(server_module.llm_tools, "propose_feature_difficulties", awaiting(returning(advice)))
    server = create_server(ModelStore(ebm=ebm), ModelOptions(provider="ollama", model="llama3"))
    is_error, text = await _call(server, "propose_difficulties", {"instance": {"a": 0.0, "b": 0.0, "c": "x"}})
    assert not is_error
    assert msgspec.json.decode(text) == {
        "difficulties": [],
        "difficulty": {"a": 0.5},
        "cost_strategy": "unit",
        "difficulty_from_model": True,
    }


async def test_llm_tools_reach_the_llm_once_through_the_client(
    continuous_ebm: FittedClassifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fake the two calls into ``ebaml.llm``, not the tools: the full path from the client to the LLM runs."""
    ebm, _ = continuous_ebm
    options = ModelOptions(provider="ollama", model="llama3")
    graph_calls: list[tuple[int, ModelOptions]] = []
    model_calls: list[ModelOptions] = []

    def fake_describe_graph(request: DescribeGraphRequest) -> str:
        assert request.ebm.term_scores_[0].tolist() == ebm.term_scores_[0].tolist()
        assert isinstance(request.model, ModelOptions)
        graph_calls.append((request.feature_index, request.model))
        return f"words about feature {request.feature_index}"

    def fake_describe_ebm(request: DescribeEBMRequest) -> EBMDescription:
        assert request.ebm.term_scores_[0].tolist() == ebm.term_scores_[0].tolist()
        assert isinstance(request.model, ModelOptions)
        model_calls.append(request.model)
        return EBMDescription(f"words about the model, call {len(model_calls)}", [])

    monkeypatch.setattr(graph_terms_module, "describe_graph_async", awaiting(fake_describe_graph))
    monkeypatch.setattr(llm_tools_module, "describe_ebm_async", awaiting(fake_describe_ebm))
    server = create_server(ModelStore(ebm=ebm), options)
    async with Client(server) as session:
        feature = await session.call_tool("describe_graph", {"term": "b"})
        missing = await session.call_tool("describe_graph", {"term": "zzz"})
        first = await session.call_tool("describe_model", {})
        second = await session.call_tool("describe_model", {})
    texts = [result.content[0].text for result in (feature, first, second)]  # pyrefly: ignore[missing-attribute] -- the tools return text content
    assert texts[0] == "words about feature 1"
    assert [msgspec.json.decode(text)["text"] for text in texts[1:]] == ["words about the model, call 1"] * 2
    assert missing.is_error
    assert graph_calls == [(1, options)]
    assert model_calls == [options]


async def test_describe_model_gives_json_with_the_failed_terms(
    continuous_ebm: FittedClassifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # contract 4: the tool names each part of the model that the description does not cover
    failure = TermFailure("b", RateLimitedError("The provider limited the rate."))

    def fake_describe_ebm(_request: DescribeEBMRequest) -> EBMDescription:
        return EBMDescription("partial", [], failed_terms=[failure])

    monkeypatch.setattr(llm_tools_module, "describe_ebm_async", awaiting(fake_describe_ebm))
    server = create_server(ModelStore(ebm=continuous_ebm[0]), ModelOptions(provider="ollama", model="llama3"))
    is_error, output = await _call(server, "describe_model")
    assert not is_error
    assert msgspec.json.decode(output) == {
        "text": "partial",
        "skipped_features": [],
        "failed_terms": [
            {"term": "b", "error_type": "RateLimitedError", "message": "The provider limited the rate."},
        ],
    }


def _without_generated_titles(schema: JSONValue) -> JSONValue:
    """Drop each title that pydantic makes from a name. mcp 2.3 writes them, and mcp 2.4 leaves them out.

    A title of a schema is a string. An argument with the name ``title`` has a schema, so it stays.

    Returns
    -------
    JSONValue
        The schema with no title.

    """
    if isinstance(schema, Mapping):
        return {
            key: _without_generated_titles(value)
            for key, value in schema.items()
            if not (key == "title" and isinstance(value, str))
        }
    if isinstance(schema, list):
        return [_without_generated_titles(item) for item in schema]
    return schema


async def test_tool_schemas_match_the_snapshot(
    continuous_ebm: FittedClassifier,
    tmp_path: Path,
) -> None:
    """The names and argument schemas of the tools are public API from 1.0.0. Regenerate the snapshot on purpose."""
    ebm, _ = continuous_ebm
    server = create_server(
        ModelStore(ebm=ebm, output_directory=tmp_path),
        ModelOptions(provider="ollama", model="llama3"),
    )
    async with Client(server) as session:
        tools = (await session.list_tools()).tools
        templates = (await session.list_resource_templates()).resource_templates
    current = {
        "tools": {
            tool.name: _without_generated_titles(tool.input_schema)
            for tool in sorted(tools, key=lambda tool: tool.name)
        },
        "resource_templates": [template.uri_template for template in templates],
    }
    expected = msgspec.json.decode(SNAPSHOT.read_bytes())
    assert current == expected


async def test_the_explanation_tool_says_what_a_missing_sufficient_reason_means(
    continuous_ebm: FittedClassifier,
    tmp_path: Path,
) -> None:
    # an agent read "no set at 95 % confidence" as "no set", and a sampled share of 1.0 as a guarantee
    ebm, _ = continuous_ebm
    async with Client(create_server(ModelStore(ebm=ebm, output_directory=tmp_path))) as session:
        tools = (await session.list_tools()).tools
    (description,) = [tool.description for tool in tools if tool.name == "explain_prediction"]
    words = " ".join((description or "").split())
    assert "null means that no set fixes the prediction at confidence_level" in words
    assert "even a share of 1 is no guarantee" in words


async def test_the_explanation_tool_keeps_the_realistic_values_by_default(continuous_ebm: FittedClassifier) -> None:
    async with Client(create_server(ModelStore(ebm=continuous_ebm[0]))) as session:
        tools = (await session.list_tools()).tools
    (description,) = [tool.description for tool in tools if tool.name == "explain_prediction"]
    words = " ".join((description or "").split())
    assert "Pass min_support 0 only if the person asks about rare or extreme values" in words
    assert "say that the sufficient reason holds for the realistic values of the others" in words


def test_main_loads_the_model_and_runs_the_server(
    continuous_ebm: FittedClassifier,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ebm, data = continuous_ebm
    save_model(ebm, tmp_path / "model.joblib")
    data.to_csv(tmp_path / "data.csv", index=False)
    started: list[tuple[MCPServer, str]] = []

    def fake_run(self: MCPServer, transport: str, **_address: str | int) -> None:
        started.append((self, transport))

    monkeypatch.setattr(MCPServer, "run", fake_run)
    main(["--model", str(tmp_path / "model.joblib"), "--data", str(tmp_path / "data.csv"), "--llm", "ollama/llama3"])
    main(["--model", str(tmp_path / "model.joblib"), "--transport", "streamable-http"])
    assert [transport for _, transport in started] == ["stdio", "streamable-http"]


async def test_main_gives_the_support_to_the_explanation_tool(
    saved_files: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, data = saved_files
    started = _capture_server(monkeypatch)
    main(["--model", str(model), "--data", str(data)])
    main(["--model", str(model), "--data", str(data), "--min-support", "0"])
    texts = [(await _call(server, "explain_prediction", {"row": 0}))[1] for server in started]
    assert [msgspec.json.decode(text)["facts"]["min_support"] for text in texts] == pytest.approx([0.01, 0.0])


@pytest.mark.parametrize("support", ["-0.01", "0.5"])
def test_main_refuses_a_share_that_no_value_can_have(support: str, saved_files: tuple[Path, Path]) -> None:
    with pytest.raises(SystemExit):
        main(["--model", str(saved_files[0]), f"--min-support={support}"])


def test_main_reads_the_label_column_and_refuses_one_that_the_data_lacks(
    continuous_ebm: FittedClassifier,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ebm, data = continuous_ebm
    save_model(ebm, tmp_path / "model.joblib")
    data.assign(outcome=ebm.predict(data)).to_csv(tmp_path / "data.csv", index=False)
    started: list[str] = []

    def fake_run(_self: MCPServer, transport: str, **_address: str | int) -> None:
        started.append(transport)

    monkeypatch.setattr(MCPServer, "run", fake_run)
    arguments = ["--model", str(tmp_path / "model.joblib"), "--data", str(tmp_path / "data.csv")]
    main([*arguments, "--labels", "outcome"])
    assert len(started) == 1
    with pytest.raises(DataFileError, match="The label column 'income' is not in the data"):
        main([*arguments, "--labels", "income"])
    assert len(started) == 1


@pytest.mark.parametrize("transport", ["stdio", "streamable-http"])
def test_log_events_go_to_stderr_and_never_to_the_protocol_channel(
    transport: str,
    continuous_ebm: FittedClassifier,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Bug: structlog printed to stdout, so a log event broke the JSON-RPC stream of the stdio server."""
    ebm, _ = continuous_ebm
    skops.io.dump(ebm, tmp_path / "model.skops")

    def fake_run(_self: MCPServer, transport: str, **_address: str | int) -> None:
        structlog.get_logger("probe").info("probe_event", transport=transport)

    monkeypatch.setattr(MCPServer, "run", fake_run)
    try:
        main(["--model", str(tmp_path / "model.skops"), "--transport", transport])
        captured = capsys.readouterr()
    finally:
        structlog.reset_defaults()  # serve configures structlog for the whole process, so undo it for the other tests
    assert not captured.out
    assert "probe_event" in captured.err


def test_main_passes_the_host_and_the_port_to_the_server(
    continuous_ebm: FittedClassifier,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ebm, _ = continuous_ebm
    skops.io.dump(ebm, tmp_path / "model.skops")
    listening: list[tuple[str, str | None, int | None]] = []

    def fake_run(_self: MCPServer, transport: str, host: str | None = None, port: int | None = None) -> None:
        listening.append((transport, host, port))

    monkeypatch.setattr(MCPServer, "run", fake_run)
    model = str(tmp_path / "model.skops")
    main(["--model", model, "--transport", "streamable-http"])
    main(["--model", model, "--transport", "streamable-http", "--host", "0.0.0.0", "--port", "9123"])  # ruff: ignore[hardcoded-bind-all-interfaces] -- the test checks the option, and the server does not start
    main(["--model", model, "--host", "0.0.0.0", "--port", "9123"])  # ruff: ignore[hardcoded-bind-all-interfaces] -- the test checks that stdio ignores the address
    assert listening == [
        ("streamable-http", "127.0.0.1", 8000),
        ("streamable-http", "0.0.0.0", 9123),  # ruff: ignore[hardcoded-bind-all-interfaces] -- the value that the test passed
        ("stdio", None, None),
    ]


def test_main_rejects_an_unknown_transport(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--model", str(tmp_path / "model.joblib"), "--transport", "carrier-pigeon"])
    assert exit_info.value.code != 0
    assert "carrier-pigeon" in capsys.readouterr().err


async def test_no_tool_takes_a_path(continuous_ebm: FittedClassifier) -> None:
    """Loading a pickle runs code, so only the user names a file, at start. No tool argument may name one."""
    ebm, _ = continuous_ebm
    server = create_server(ModelStore(ebm=ebm), ModelOptions(provider="ollama", model="llama3"))
    async with Client(server) as session:
        tools = (await session.list_tools()).tools
    argument_names = {name for tool in tools for name in tool.input_schema.get("properties", {})}
    assert not {name for name in argument_names if any(part in name for part in ("path", "file", "dir", "url"))}


def test_only_the_command_loads_files() -> None:
    """Only ``serve``, which gets its paths from the command line, calls ``load_model`` and ``load_data``."""
    tree = ast.parse(Path(server_module.__file__).read_text(encoding="utf-8"))
    callers = {
        function.name
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef)
        for call in ast.walk(function)
        if isinstance(call, ast.Call) and ast.unparse(call.func) in {"load_model", "load_data"}
    }
    # ast.walk also visits the functions that a function holds, so a tool inside create_server would add its parent
    assert callers == {"serve"}


async def test_a_tool_argument_with_a_path_loads_no_file(
    continuous_ebm: FittedClassifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An agent cannot make the server load a file, even if it adds an argument that names a path."""
    ebm, data = continuous_ebm

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("a tool loaded a file")

    monkeypatch.setattr(server_module, "load_model", forbidden)
    monkeypatch.setattr(server_module, "load_data", forbidden)
    monkeypatch.setattr(model_store.joblib, "load", forbidden)
    server = create_server(ModelStore(ebm=ebm, data=as_frame(data)), ModelOptions(provider="ollama", model="llama3"))
    attempts: tuple[tuple[str, dict[str, object]], ...] = (
        ("get_graph", {"term": "/etc/passwd", "path": "/etc/passwd"}),
        ("explain_prediction", {"row": 0, "model": "../evil.joblib"}),
        ("get_model_summary", {"path": "../evil.joblib"}),
    )
    for name, arguments in attempts:
        is_error, _ = await _call(server, name, arguments)
        assert is_error == (name == "get_graph")


def _command() -> str:
    """Find the ``ebaml-mcp`` script that the project installs next to the Python of the tests.

    ``shutil.which`` adds the extension of an executable file of the platform, which is ``.exe`` on Windows.

    Returns
    -------
    str
        The path of the script.

    """
    command = shutil.which("ebaml-mcp", path=str(Path(sys.executable).parent))
    assert command is not None, "install the package with `uv sync --extra mcp`"
    return command


@pytest.fixture
def saved_files(
    continuous_ebm: FittedClassifier,
    tmp_path: Path,
) -> tuple[Path, Path]:
    ebm, data = continuous_ebm
    skops.io.dump(ebm, tmp_path / "model.skops")
    data.to_csv(tmp_path / "data.csv", index=False)
    return tmp_path / "model.skops", tmp_path / "data.csv"


async def test_the_real_command_serves_the_tools_over_stdio(saved_files: tuple[Path, Path]) -> None:
    """Start ``ebaml-mcp`` as a client does. This needs no LLM key, because the command has no ``--llm``."""
    model, data = saved_files
    parameters = StdioServerParameters(command=_command(), args=["--model", str(model), "--data", str(data)])
    async with Client(parameters) as session:
        names = {tool.name for tool in (await session.list_tools()).tools}
        summary = await session.call_tool("get_model_summary", {})
        features = await session.call_tool("list_features", {})
        graph = await session.call_tool("get_graph", {"term": "a"})
        explanation = await session.call_tool("explain_prediction", {"row": 0})
    texts = [result.content[0].text for result in (summary, features, graph, explanation)]  # pyrefly: ignore[missing-attribute] -- the tools return text content
    assert names == {
        "get_model_summary",
        "list_features",
        "get_graph",
        "get_graph_image",
        "explain_prediction",
        "get_row_counts",
        *EDIT_TOOL_NAMES,
    }
    assert not any(result.is_error for result in (summary, features, graph, explanation))
    assert msgspec.json.decode(texts[0])["kind"] == "BinaryClassifier"
    assert msgspec.json.decode(texts[1])["features"][0]["name"] == "a"
    assert "Feature Name: a" in texts[2]
    assert set(msgspec.json.decode(texts[3])) == {"facts", "texts", "session"}


async def test_the_real_command_listens_with_streamable_http_on_the_given_port(saved_files: tuple[Path, Path]) -> None:
    model, _ = saved_files
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [_command(), "--model", str(model), "--transport", "streamable-http", "--host", "127.0.0.1"]
    async with await anyio.open_process([*command, "--port", str(port)], stderr=asyncio.subprocess.DEVNULL) as process:
        try:
            names = await _tool_names_when_ready(f"http://127.0.0.1:{port}/mcp")
        finally:
            process.terminate()
    assert "get_model_summary" in names


async def _tool_names_when_ready(url: str) -> set[str]:
    """List the tools of the server at the URL. Retry for up to 30 seconds while the server starts.

    Returns
    -------
    set[str]
        The names of the tools.

    """
    for _attempt in range(60):
        try:
            async with Client(url) as session:
                return {tool.name for tool in (await session.list_tools()).tools}
        except (OSError, ExceptionGroup):
            await asyncio.sleep(0.5)
    pytest.fail("the HTTP server did not start in 30 seconds")


@pytest.mark.parametrize("case", PARTIAL_CASES)
@pytest.mark.parametrize("kind", PARTIAL_KINDS)
async def test_the_tools_name_or_reject_a_model_that_they_cover_in_part(
    partial_models: dict[tuple[str, str], tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, Any]],
    kind: str,
    case: str,
) -> None:
    # contract 4: the summary and the list name the pair terms, the graph tools read each of them, the feature list has
    # the features with a graph only, and the explain tool serves a pair term and rejects a removed main effect
    ebm, data = partial_models[kind, case]
    server = create_server(ModelStore(ebm=ebm))
    summary = msgspec.json.decode((await _call(server, "get_model_summary"))[1])
    listing = msgspec.json.decode((await _call(server, "list_features"))[1])
    names = list(ebm.feature_names_in_)
    pair_terms = [name for name, term in zip(ebm.term_names_, ebm.term_features_, strict=True) if len(term) > 1]
    with_graph = {names[term[0]] for term in ebm.term_features_ if len(term) == 1}
    assert (summary["pair_terms"], summary["zero_pair_terms"]) == (pair_terms, [])
    assert [pair_term["name"] for pair_term in listing["pair_terms"]] == pair_terms
    assert len(pair_terms) == (1 if case == "interaction" else 0)
    for pair_term in pair_terms:
        is_error, table = await _call(server, "get_graph", {"term": pair_term})
        assert not is_error
        assert f"Term Name: {pair_term}" in table
    assert summary["feature_count"] == len(with_graph)
    assert {feature["name"] for feature in listing["features"]} == with_graph
    assert (REMOVED_FEATURE in with_graph) == (case == "interaction")
    is_error, message = await _call(server, "explain_prediction", {"instance": instance_of(data, 0)})
    assert is_error == (case != "interaction")
    if case != "interaction":
        assert "main-effect term for every feature" in message


async def test_an_agent_edits_the_model_from_the_bins_to_the_history(binary_server: MCPServer) -> None:
    bins = msgspec.json.decode((await _call(binary_server, "list_bins", {"term": "a"}))[1])
    assert bins["bins"][0]["number"] == 0
    assert bins["session"] == {"revision": "original", "head": "original", "edit_count": 0}
    before = await _call(binary_server, "get_graph", {"term": "a"})
    preview = msgspec.json.decode((await _call(binary_server, "preview_edit", {"edit": LOW_BINS}))[1])
    assert not preview["applied"]
    assert preview["effect_on_data"]["row_count"] == 600
    assert await _call(binary_server, "get_graph", {"term": "a"}) == before
    applied_error, applied_text = await _call(
        binary_server,
        "apply_edit",
        {"edit": LOW_BINS, "reason": "Low values are rare", "expected_revision": "original"},
    )
    applied = msgspec.json.decode(applied_text)
    head = applied["session"]["head"]
    assert not applied_error
    assert applied["applied"]
    assert applied["report"]["revision"] == head
    assert applied["session"]["edit_count"] == 1
    assert await _call(binary_server, "get_graph", {"term": "a"}) != before
    assert (await _call(binary_server, "get_graph", {"term": "a", "revision": "original"}))[1].split("\n", 1)[1] == (
        before[1].split("\n", 1)[1]
    )
    listing = msgspec.json.decode((await _call(binary_server, "list_edits", {"include_replay_json": True}))[1])
    assert [commit["reason"] for commit in listing["commits"]] == ["Low values are rare"]
    assert msgspec.json.decode(listing["replay_json"])["head"] == head
    undone = msgspec.json.decode((await _call(binary_server, "undo_edit", {"expected_revision": head}))[1])
    assert undone["session"] == {"revision": "original", "head": "original", "edit_count": 0}
    assert msgspec.json.decode((await _call(binary_server, "list_edits"))[1])["undone"] == [head]
    redone = msgspec.json.decode((await _call(binary_server, "redo_edit"))[1])
    assert redone["session"]["head"] == head
    moved = msgspec.json.decode((await _call(binary_server, "checkout_edit", {"revision": "original"}))[1])
    assert moved["action"] == "checkout"
    assert moved["session"]["edit_count"] == 0


async def test_an_agent_checks_a_constraint_and_applies_its_repair(binary_server: MCPServer) -> None:
    constraint = {"kind": "FixedScore", "feature": "a", "selection": {"kind": "MissingBin"}, "value": 1.0}
    error, text = await _call(binary_server, "check_constraints", {"constraints": [constraint]})
    check = msgspec.json.decode(text)
    assert not error
    assert check["constraint_count"] == 1
    (violation,) = check["violations"]
    assert violation["bins"] == ["missing"]
    applied_error, _ = await _call(binary_server, "apply_edit", {"edit": violation["repair"], "reason": "Test"})
    assert not applied_error
    after = msgspec.json.decode((await _call(binary_server, "check_constraints", {"constraints": [constraint]}))[1])
    assert after["violations"] == []


async def test_check_constraints_reports_an_unknown_kind_as_a_tool_error(binary_server: MCPServer) -> None:
    error, text = await _call(binary_server, "check_constraints", {"constraints": [{"kind": "Pretty"}]})
    assert error
    assert "The constraint needs a field 'kind' with one of" in text


async def test_an_agent_reads_the_effect_of_an_edit_and_the_subgroups_that_it_reaches(binary_server: MCPServer) -> None:
    await _call(binary_server, "apply_edit", {"edit": LOW_BINS, "reason": "Low values are rare"})
    error, text = await _call(binary_server, "get_edit_effect", {"subgroup_feature": "c", "subgroup_value": "x"})
    effect = msgspec.json.decode(text)
    assert not error
    assert [scope["scope"] for scope in effect["effect"]["scopes"]] == ["all rows", "affected rows", "subgroup"]
    assert "no label column" in effect["note"]
    profile = msgspec.json.decode((await _call(binary_server, "get_affected_profile"))[1])
    assert profile["profile"]["edited_feature"] == "a"
    half_error, half_text = await _call(binary_server, "get_edit_effect", {"subgroup_feature": "c"})
    assert half_error
    assert "A subgroup needs both" in half_text


async def test_the_edit_tools_report_a_bad_call_as_a_tool_error_that_says_how_to_repair_it(
    binary_server: MCPServer,
) -> None:
    unknown_kind = await _call(binary_server, "apply_edit", {"edit": {"kind": "Explode"}, "reason": "Test"})
    no_reason = await _call(binary_server, "apply_edit", {"edit": LOW_BINS, "reason": " "})
    bad_bins = await _call(
        binary_server,
        "preview_edit",
        {"edit": {**LOW_BINS, "selection": {"kind": "Bins", "first": 0, "last": 999}}},
    )
    unknown_feature = await _call(binary_server, "list_bins", {"term": "zzz"})
    unknown_revision = await _call(binary_server, "get_graph", {"term": "a", "revision": "abc"})
    nothing_to_undo = await _call(binary_server, "undo_edit")
    assert all(is_error for is_error, _ in (unknown_kind, no_reason, bad_bins, unknown_feature, unknown_revision))
    assert nothing_to_undo[0]
    assert "one of ['Align'" in unknown_kind[1]
    assert "A message is needed" in no_reason[1]
    assert "bin numbers go from 0 to" in bad_bins[1]
    assert "The features are ['a', 'b', 'c']" in unknown_feature[1]
    assert "The revisions are ['original', 'current']" in unknown_revision[1]
    assert "no edit to undo" in nothing_to_undo[1]
    assert msgspec.json.decode((await _call(binary_server, "list_edits"))[1])["commits"] == []


async def test_a_stale_expected_revision_fails_and_tells_the_agent_the_current_head(binary_server: MCPServer) -> None:
    head = msgspec.json.decode((await _call(binary_server, "apply_edit", {"edit": LOW_BINS, "reason": "First"}))[1])[
        "session"
    ]["head"]
    stale_calls: tuple[tuple[str, dict[str, object]], ...] = (
        ("apply_edit", {"edit": LOW_BINS, "reason": "Second", "expected_revision": "original"}),
        ("undo_edit", {"expected_revision": "original"}),
        ("redo_edit", {"expected_revision": "original"}),
        ("checkout_edit", {"revision": "original", "expected_revision": "original"}),
    )
    for name, arguments in stale_calls:
        is_error, text = await _call(binary_server, name, arguments)
        assert is_error
        assert f"The head of the session is {head!r}, and the call expected 'original'" in text
    assert msgspec.json.decode((await _call(binary_server, "list_edits"))[1])["session"]["edit_count"] == 1


async def test_two_clients_that_edit_at_once_lose_no_edit(binary_server: MCPServer) -> None:
    async def edit_five_times(client_number: int) -> None:
        async with Client(binary_server) as session:
            for step in range(5):
                result = await session.call_tool(
                    "apply_edit",
                    {"edit": LOW_BINS, "reason": f"client {client_number}, step {step}"},
                )
                assert not result.is_error

    async with anyio.create_task_group() as group:
        group.start_soon(edit_five_times, 1)
        group.start_soon(edit_five_times, 2)
    listing = msgspec.json.decode((await _call(binary_server, "list_edits"))[1])
    reasons = {commit["reason"] for commit in listing["commits"]}
    assert listing["session"]["edit_count"] == 10
    assert reasons == {f"client {number}, step {step}" for number, step in itertools.product((1, 2), range(5))}
    assert [commit["sequence"] for commit in listing["commits"]] == list(range(10))


async def test_the_edit_tools_edit_a_multiclass_model_by_class(
    multiclass_ebm: ExplainableBoostingClassifier,
) -> None:
    server = create_server(ModelStore(ebm=multiclass_ebm))
    one_class = {**LOW_BINS, "class_label": "mid"}
    calls: tuple[tuple[str, dict[str, object]], ...] = (
        ("list_bins", {"term": "a"}),
        ("preview_edit", {"edit": one_class}),
        ("apply_edit", {"edit": one_class, "reason": "Test"}),
        ("list_edits", {}),
        ("undo_edit", {}),
    )
    for name, arguments in calls:
        is_error, text = await _call(server, name, arguments)
        assert not is_error, text
    is_error, text = await _call(server, "preview_edit", {"edit": {**LOW_BINS, "class_label": "top"}})
    assert is_error
    assert "The model has no class 'top'" in text
    assert not (await _call(server, "get_model_summary"))[0]


async def test_every_read_tool_and_the_explain_tool_use_the_edited_copy_after_an_edit(
    continuous_ebm: FittedClassifier,
) -> None:
    ebm, data = continuous_ebm
    server = create_server(ModelStore(ebm=ebm, data=as_frame(data)))
    zero_a = {"kind": "SetScores", "feature": "a", "selection": {"kind": "WholeGraph"}, "value": 0.0}
    explain: dict[str, object] = {"row": 0}
    before_explain = msgspec.json.decode((await _call(server, "explain_prediction", explain))[1])
    before_features = msgspec.json.decode((await _call(server, "list_features"))[1])
    await _call(server, "apply_edit", {"edit": zero_a, "reason": "The model must not use a"})
    after_explain = msgspec.json.decode((await _call(server, "explain_prediction", explain))[1])
    after_features = msgspec.json.decode((await _call(server, "list_features"))[1])
    original_features = msgspec.json.decode((await _call(server, "list_features", {"revision": "original"}))[1])
    assert after_explain["facts"] != before_explain["facts"]
    assert after_features["features"][0]["name"] != "a"
    assert before_features["features"][0]["name"] == "a"
    assert original_features["features"] == before_features["features"]
    assert after_features["session"]["edit_count"] == 1
    assert msgspec.json.decode((await _call(server, "get_model_summary"))[1])["session"]["edit_count"] == 1
    earlier = msgspec.json.decode((await _call(server, "explain_prediction", {**explain, "revision": "original"}))[1])
    assert earlier["facts"] == before_explain["facts"]


def _capture_server(monkeypatch: pytest.MonkeyPatch) -> list[MCPServer]:
    """Replace ``MCPServer.run`` so that ``main`` builds the server and puts it in a list.

    Returns
    -------
    list[MCPServer]
        The list. Each call of ``main`` adds the server that it built.

    """
    started: list[MCPServer] = []

    def fake_run(self: MCPServer, **_options: str | int) -> None:
        started.append(self)

    monkeypatch.setattr(MCPServer, "run", fake_run)
    return started


async def test_a_session_of_edits_and_saves_leaves_the_model_file_as_it_was_and_a_later_session_continues(
    saved_files: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, data = saved_files
    before = model.read_bytes()
    output = tmp_path / "out" / "nested"
    started = _capture_server(monkeypatch)
    main(["--model", str(model), "--data", str(data), "--output-dir", str(output)])
    (server,) = started
    assert output.is_dir()
    for reason in ("Low values are rare", "The effect of a is capped"):
        assert not (await _call(server, "apply_edit", {"edit": LOW_BINS, "reason": reason}))[0]
    saved = msgspec.json.decode((await _call(server, "save_model", {"message": "Cap a"}))[1])
    assert model.read_bytes() == before
    history = output / saved["history_file"]
    assert history.exists()
    started.clear()
    main(["--model", str(model), "--output-dir", str(output), "--edits", str(history)])
    (continued,) = started
    listing = msgspec.json.decode((await _call(continued, "list_edits"))[1])
    assert [commit["reason"] for commit in listing["commits"]] == [
        "Low values are rare",
        "The effect of a is capped",
        "Cap a",
    ]
    assert listing["session"]["edit_count"] == 2
    more = msgspec.json.decode((await _call(continued, "apply_edit", {"edit": LOW_BINS, "reason": "A third edit"}))[1])
    assert more["session"]["edit_count"] == 3
    assert model.read_bytes() == before


def test_a_history_of_another_model_stops_the_server_at_start(
    saved_files: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    regression_ebm: ExplainableBoostingRegressor,
) -> None:
    model, _ = saved_files
    other = tmp_path / "other.skops"
    skops.io.dump(regression_ebm, other)
    started = _capture_server(monkeypatch)
    main(["--model", str(model), "--output-dir", str(tmp_path / "out")])
    session = started[0]
    asyncio.run(_call(session, "apply_edit", {"edit": LOW_BINS, "reason": "Low values are rare"}))
    saved = msgspec.json.decode(asyncio.run(_call(session, "save_model", {"message": "Cap a"}))[1])
    history = tmp_path / "out" / saved["history_file"]
    with pytest.raises(HistoryError, match="not the model that the history started from"):
        main(["--model", str(other), "--edits", str(history)])
    assert len(started) == 1


async def test_the_server_without_output_dir_has_no_save_tool_and_the_command_names_both_options(
    saved_files: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model, _ = saved_files
    started = _capture_server(monkeypatch)
    main(["--model", str(model)])
    async with Client(started[0]) as session:
        names = {tool.name for tool in (await session.list_tools()).tools}
    assert "save_model" not in names
    assert names >= EDIT_TOOL_NAMES
    main(["--help"])
    help_text = capsys.readouterr().out
    assert "--output-dir" in help_text
    assert "--edits" in help_text


async def _call_contents(
    server: MCPServer,
    name: str,
    arguments: dict[str, object],
) -> tuple[bool, list[TextContent | ImageContent]]:
    async with Client(server) as session:
        result = await session.call_tool(name, arguments)
    contents = [content for content in result.content if isinstance(content, TextContent | ImageContent)]
    assert len(contents) == len(result.content)
    return result.is_error, contents


async def test_get_graph_image_returns_a_note_and_the_png_of_the_graph(
    binary_server: MCPServer,
    continuous_ebm: FittedClassifier,
) -> None:
    ebm, _ = continuous_ebm
    is_error, contents = await _call_contents(binary_server, "get_graph_image", {"term": "a"})
    note, image = contents
    assert not is_error
    assert isinstance(note, TextContent)
    assert note.text == "Revision original. The head is original, and it holds 0 applied edits."
    assert isinstance(image, ImageContent)
    assert image.mime_type == "image/png"
    expected = graph_png(EBMGraph.from_ebm(ebm, 0), GraphImageOptions(score_axis=model_kind(ebm).score_axis))
    assert base64.b64decode(image.data) == expected


async def test_get_graph_image_of_an_unknown_feature_is_an_error(binary_server: MCPServer) -> None:
    is_error, contents = await _call_contents(binary_server, "get_graph_image", {"term": "no_such_feature"})
    assert is_error
    assert isinstance(contents[0], TextContent)
    assert "no_such_feature" in contents[0].text


@pytest.mark.parametrize("kind", PARTIAL_KINDS)
async def test_get_graph_image_names_or_rejects_what_a_partial_model_leaves_out_of_the_image(
    partial_models: dict[tuple[str, str], tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, Any]],
    kind: str,
) -> None:
    # contract 4: the image of a feature of a pair term names the term, and a feature without a graph has no image
    interaction_ebm, _ = partial_models[kind, "interaction"]
    names = list(interaction_ebm.feature_names_in_)
    pair, term = next(
        (name, features)
        for name, features in zip(interaction_ebm.term_names_, interaction_ebm.term_features_, strict=True)
        if len(features) > 1
    )
    server = create_server(ModelStore(ebm=interaction_ebm))
    _, contents = await _call_contents(server, "get_graph_image", {"term": names[term[0]]})
    assert isinstance(contents[0], TextContent)
    assert contents[0].text.endswith(f"which the image does not show: {pair}.")
    removed_ebm, _ = partial_models[kind, "removed_term"]
    is_error, removed = await _call_contents(
        create_server(ModelStore(ebm=removed_ebm)),
        "get_graph_image",
        {"term": REMOVED_FEATURE},
    )
    assert is_error
    assert isinstance(removed[0], TextContent)
    assert "main-effect term" in removed[0].text
