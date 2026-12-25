"""What every tool of the MCP server does with its result and with an error of the package."""

import contextlib
from collections.abc import Generator

from mcp.server.mcpserver.exceptions import ToolError

from ebaml.core.custom_types import JSONValue
from ebaml.core.exceptions import EBaMlError
from ebaml.core.json_codec import to_json


def json_reply(value: JSONValue) -> str:
    """Write a value as JSON text.

    Returns
    -------
    str
        The text.

    """
    return to_json(value, indent=True).decode()


@contextlib.contextmanager
def tool_errors() -> Generator[None]:
    """Turn a package error into a tool error with its message. Other errors pass on.

    Raises
    ------
    ToolError
        If the body raises an ``EBaMlError``.

    """
    try:
        yield
    except EBaMlError as error:
        raise ToolError(str(error)) from error
