"""Tests of the registration of the tools that read predictions."""

import msgspec
import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer
from mcp_types import TextContent

from ebaml.mcp.model_store import ModelStore
from ebaml.mcp.prediction_tools import register_prediction_tools
from tests.unit.ebaml.conftest import FittedClassifier, as_frame

pytestmark = pytest.mark.anyio


async def test_the_registration_adds_the_two_tools_of_the_predictions(continuous_ebm: FittedClassifier) -> None:
    server = MCPServer("test")
    register_prediction_tools(server, ModelStore(ebm=continuous_ebm[0]))
    async with Client(server) as session:
        tools = (await session.list_tools()).tools
    assert {tool.name for tool in tools} == {"explain_prediction", "get_row_counts"}


@pytest.mark.parametrize("min_support", [0.0, 0.05])
async def test_the_setting_of_the_server_is_the_default_of_the_tool(
    min_support: float,
    continuous_ebm: FittedClassifier,
) -> None:
    server = MCPServer("test")
    ebm, data = continuous_ebm
    register_prediction_tools(server, ModelStore(ebm=ebm, data=as_frame(data)), min_support)
    async with Client(server) as session:
        (tool,) = [tool for tool in (await session.list_tools()).tools if tool.name == "explain_prediction"]
        result = await session.call_tool("explain_prediction", {"row": 0})
    assert tool.input_schema["properties"]["min_support"]["default"] == pytest.approx(min_support)
    (content,) = result.content
    assert isinstance(content, TextContent)
    assert msgspec.json.decode(content.text)["facts"]["min_support"] == pytest.approx(min_support)
