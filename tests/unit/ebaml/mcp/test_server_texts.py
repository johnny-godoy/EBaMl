"""Tests of the texts that tell an agent how to work with the tools."""

import re
from pathlib import Path

import pytest
from mcp import Client

from ebaml.mcp import server_texts
from ebaml.mcp.model_store import ModelStore
from ebaml.mcp.server import create_server
from tests.unit.ebaml.conftest import FittedClassifier

pytestmark = pytest.mark.anyio

# a word with an underscore after "call", "with" or "read" names a tool
TOOL_NAME: re.Pattern[str] = re.compile(r"(?:[Cc]all|with|and) ([a-z]+(?:_[a-z]+)+)")


@pytest.mark.parametrize(
    ("text", "named"),
    [
        (server_texts.SERVER_INSTRUCTIONS, "explain_prediction"),
        (server_texts.EDIT_WORKFLOW, "preview_edit"),
        (server_texts.CONSTRAINT_WORKFLOW, "check_constraints"),
    ],
)
async def test_each_tool_that_a_text_names_exists(
    continuous_ebm: FittedClassifier,
    tmp_path: Path,
    text: str,
    named: str,
) -> None:
    ebm, _ = continuous_ebm
    async with Client(create_server(ModelStore(ebm=ebm, output_directory=tmp_path))) as session:
        tools = {tool.name for tool in (await session.list_tools()).tools}
    found = set(TOOL_NAME.findall(text))
    assert named in found
    assert found <= tools
