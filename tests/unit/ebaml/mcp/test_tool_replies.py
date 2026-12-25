"""Tests of the replies that the tools of the MCP server share."""

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from ebaml.core.exceptions import InvalidInstanceError
from ebaml.mcp.tool_replies import json_reply, tool_errors


def test_a_reply_is_indented_json() -> None:
    assert json_reply({"revision": "current"}) == '{\n  "revision": "current"\n}'


def test_an_error_of_the_package_becomes_a_tool_error_with_its_message() -> None:
    msg = "Give exactly one of instance and row."
    with pytest.raises(ToolError, match=msg), tool_errors():
        raise InvalidInstanceError(msg)


def test_another_error_passes_on() -> None:
    msg = "a bug"
    with pytest.raises(KeyError, match=msg), tool_errors():
        raise KeyError(msg)
