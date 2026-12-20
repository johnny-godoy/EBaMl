"""The LLM tools of the MCP server, through an in-memory client, the real describe functions and a local LLM server."""

import msgspec
import pytest
from mcp import Client
from mcp_types import TextContent

from ebaml import ModelOptions
from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.mcp.model_store import ModelStore
from ebaml.mcp.server import create_server
from tests.conftest import FakeLLM, Reply
from tests.unit.ebaml.conftest import PandasFrame, as_frame

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def served(
    binary_data_and_model: tuple[PandasFrame, ExplainableBoostingClassifier],
    llm_model: ModelOptions,
) -> tuple[ModelStore, ModelOptions]:
    features, ebm = binary_data_and_model
    return ModelStore(ebm=ebm, data=as_frame(features)), llm_model


async def _call(
    store: ModelStore,
    llm: ModelOptions | None,
    name: str,
    arguments: dict[str, object],
) -> tuple[bool, str]:
    async with Client(create_server(store, llm)) as session:
        result = await session.call_tool(name, arguments)
    (content,) = result.content
    assert isinstance(content, TextContent)
    return result.is_error, content.text


async def test_describe_graph_sends_the_three_turns_of_that_feature_and_returns_the_reply(
    served: tuple[ModelStore, ModelOptions],
    fake_llm: FakeLLM,
) -> None:
    store, llm = served
    fake_llm.handler = lambda _request: Reply(text="The age graph.")
    is_error, text = await _call(store, llm, "describe_graph", {"term": "age"})
    assert not is_error
    assert text == "The age graph."
    assert len(fake_llm.requests) == 3
    (first,) = (request for request in fake_llm.requests if request.turns == 1)
    assert "Feature Name: age" in first.prompt


async def test_describe_model_asks_once_and_keeps_the_text_for_the_revision(
    served: tuple[ModelStore, ModelOptions],
    fake_llm: FakeLLM,
) -> None:
    store, llm = served
    first = await _call(store, llm, "describe_model", {})
    sent = len(fake_llm.requests)
    second = await _call(store, llm, "describe_model", {})
    assert first == second
    assert sent > 0
    assert len(fake_llm.requests) == sent, "the second call must send no request"


async def test_describe_model_names_a_feature_that_the_provider_rate_limits(
    served: tuple[ModelStore, ModelOptions],
    fake_llm: FakeLLM,
) -> None:
    store, llm = served
    fake_llm.handler = lambda request: Reply(status=429) if "Feature Name: fare" in request.prompt else Reply()
    is_error, text = await _call(store, llm, "describe_model", {})
    assert not is_error, text
    failed = msgspec.json.decode(text)["failed_terms"]
    assert [(failure["term"], failure["error_type"]) for failure in failed] == [("fare", "RateLimitedError")]


async def test_an_edit_makes_the_server_describe_the_new_head_again(
    served: tuple[ModelStore, ModelOptions],
    fake_llm: FakeLLM,
) -> None:
    store, llm = served
    await _call(store, llm, "describe_model", {})
    sent = len(fake_llm.requests)
    edit = {"kind": "Shift", "feature": "age", "selection": {"kind": "WholeGraph"}, "delta": 0.5}
    is_error, text = await _call(store, llm, "apply_edit", {"edit": edit, "reason": "integration test"})
    assert not is_error, text
    await _call(store, llm, "describe_model", {})
    assert len(fake_llm.requests) > sent


async def test_a_rejected_key_is_a_tool_error_with_the_steps_to_fix_it(
    served: tuple[ModelStore, ModelOptions],
    fake_llm: FakeLLM,
) -> None:
    store, llm = served
    fake_llm.handler = lambda _request: Reply(status=401)
    is_error, text = await _call(store, llm, "describe_graph", {"term": "age"})
    assert is_error
    assert "rejected the API key" in text
    assert "To fix it" in text


async def test_a_server_without_an_llm_has_no_describe_tools_and_sends_nothing(
    served: tuple[ModelStore, ModelOptions],
    fake_llm: FakeLLM,
) -> None:
    store, _ = served
    async with Client(create_server(store)) as session:
        names = {tool.name for tool in (await session.list_tools()).tools}
    assert not {"describe_graph", "describe_model"} & names
    assert fake_llm.requests == []


async def test_describe_graph_describes_the_feature_that_the_agent_names_and_not_the_first_one(
    served: tuple[ModelStore, ModelOptions],
    fake_llm: FakeLLM,
) -> None:
    store, llm = served
    is_error, _ = await _call(store, llm, "describe_graph", {"term": "fare"})
    assert not is_error
    (first,) = (request for request in fake_llm.requests if request.turns == 1)
    assert "Feature Name: fare" in first.prompt
    assert "Feature Name: age" not in first.prompt


@pytest.fixture
def served_pairs(
    binary_data_and_model: tuple[PandasFrame, ExplainableBoostingClassifier],
    llm_model: ModelOptions,
) -> tuple[ModelStore, ModelOptions, str]:
    features, ebm = binary_data_and_model
    pairwise = ExplainableBoostingClassifier(interactions=[(0, 1)], random_state=0).fit(features, ebm.predict(features))
    (term,) = [name for name in pairwise.term_names_ if " & " in name]
    return ModelStore(ebm=pairwise), llm_model, term


async def test_describe_graph_of_a_pair_term_sends_the_table_of_that_term(
    served_pairs: tuple[ModelStore, ModelOptions, str],
    fake_llm: FakeLLM,
) -> None:
    store, llm, term = served_pairs
    is_error, _ = await _call(store, llm, "describe_graph", {"term": term})
    assert not is_error
    assert len(fake_llm.requests) == 3
    assert all(f"Term Name: {term}" in request.prompt for request in fake_llm.requests)


async def test_describe_model_with_describe_pairs_sends_the_table_of_the_pair_term(
    served_pairs: tuple[ModelStore, ModelOptions, str],
    fake_llm: FakeLLM,
) -> None:
    store, llm, term = served_pairs
    is_error, _ = await _call(store, llm, "describe_model", {"describe_pairs": True})
    assert not is_error
    assert any(f"Term Name: {term}" in request.prompt for request in fake_llm.requests)


async def test_describe_model_without_describe_pairs_sends_no_table_of_a_pair_term(
    served_pairs: tuple[ModelStore, ModelOptions, str],
    fake_llm: FakeLLM,
) -> None:
    store, llm, term = served_pairs
    is_error, _ = await _call(store, llm, "describe_model", {})
    assert not is_error
    assert not any(f"Term Name: {term}" in request.prompt for request in fake_llm.requests)
