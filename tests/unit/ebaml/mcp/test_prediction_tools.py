"""Tests of the registration of the tools that read predictions."""

import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer

from ebaml.mcp.model_store import ModelStore
from ebaml.mcp.prediction_tools import register_prediction_tools
from tests.unit.ebaml.conftest import FittedClassifier

pytestmark = pytest.mark.anyio


async def test_the_registration_adds_the_two_tools_of_the_predictions(continuous_ebm: FittedClassifier) -> None:
    server = MCPServer("test")
    register_prediction_tools(server, ModelStore(ebm=continuous_ebm[0]))
    async with Client(server) as session:
        tools = (await session.list_tools()).tools
    assert {tool.name for tool in tools} == {"explain_prediction", "get_row_counts"}
