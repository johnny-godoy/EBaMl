"""The prompts of the BAML agent name only tools that the MCP server offers.

The agent prompts of ``baml_src/mcp_agent.baml`` tell the model which tool to call for each step. If the server
renames or removes a tool and the prompt keeps the old name, the model asks for a tool that does not exist, and the
step fails at run time. This test reads both sources of truth: the prompt text and the tool catalog of the server.
"""

import re
from pathlib import Path

import pytest
from mcp import Client

from ebaml import ModelOptions
from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.mcp.model_store import ModelStore
from ebaml.mcp.server import create_server
from tests.unit.ebaml.conftest import PandasFrame, as_frame

pytestmark = pytest.mark.anyio

AGENT_PROMPTS = Path(__file__).parents[2] / "baml_src" / "mcp_agent.baml"
# a comment quotes BAML names in backticks too, so the comments go before the template strings are read
COMMENT: re.Pattern[str] = re.compile(r"^\s*//.*$", re.MULTILINE)
TEMPLATE: re.Pattern[str] = re.compile(r"`([^`]*)`")
# an interpolation (`${...}`) and an XML tag (`<tool_policy>`) hold BAML names and not prompt words
NOT_PROMPT_WORDS: re.Pattern[str] = re.compile(r"\$\{[^}]*\}|</?[a-z_]+>")
# a snake_case word of a prompt names a tool, because the prompts write every other name in plain words
SNAKE_CASE_WORD: re.Pattern[str] = re.compile(r"\b[a-z]+(?:_[a-z]+)+\b")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _prompt_tool_names() -> set[str]:
    """Read the snake_case words of the template strings of the agent prompts.

    Returns
    -------
    set[str]
        The words.

    """
    source = COMMENT.sub("", AGENT_PROMPTS.read_text(encoding="utf-8"))
    templates = TEMPLATE.findall(source)
    return {word for template in templates for word in SNAKE_CASE_WORD.findall(NOT_PROMPT_WORDS.sub("", template))}


async def test_each_tool_that_the_agent_prompts_name_is_a_tool_of_the_server(
    binary_data_and_model: tuple[PandasFrame, ExplainableBoostingClassifier],
    tmp_path: Path,
) -> None:
    features, ebm = binary_data_and_model
    # the save tool and the LLM tools exist only with their options, and the prompts name both
    store = ModelStore(ebm=ebm, data=as_frame(features), output_directory=tmp_path)
    async with Client(create_server(store, ModelOptions(provider="ollama", model="llama3"))) as session:
        server_tools = {tool.name for tool in (await session.list_tools()).tools}
    named = _prompt_tool_names()
    assert named, "the prompts name no tool, so the pattern no longer reads them"
    assert named <= server_tools, f"the prompts name tools that the server does not offer: {named - server_tools}"
