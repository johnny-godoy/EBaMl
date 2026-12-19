"""Tests of the MCP workloads of the performance benchmark."""

from pathlib import Path

import jsonschema  # pyrefly: ignore[untyped-import] -- mcp installs jsonschema, and no stub package is a dependency
import msgspec
import pytest
from benchmark.performance.mcp_workloads import LLM_TOOLS, READ_TOOLS, WRITE_SETUP, WRITE_TOOLS, mcp_workloads

TOOLS = msgspec.json.decode((Path(__file__).resolve().parents[2] / "ebaml" / "mcp" / "tool_schemas.json").read_bytes())[
    "tools"
]
CALLS = {**READ_TOOLS, **WRITE_TOOLS, **LLM_TOOLS}


@pytest.mark.parametrize("name", sorted(CALLS))
def test_the_arguments_of_each_workload_fit_the_schema_of_its_tool(name: str) -> None:
    # The performance job is the only run of these calls, so a renamed argument (list_bins: feature to term) failed
    # there alone. The schema file is the snapshot of the tools that the unit suite checks against the server.
    assert name in TOOLS, f"the workload calls the tool {name}, which the server does not have"
    jsonschema.validate(CALLS[name], TOOLS[name])


def test_each_tool_that_changes_the_session_has_a_setup() -> None:
    assert set(WRITE_SETUP) == set(WRITE_TOOLS)


def test_the_table_of_workloads_has_one_workload_for_each_tool_and_the_session() -> None:
    names = {workload.name for workload in mcp_workloads()}
    assert names == {"mcp.session", *(f"mcp.{name}" for name in CALLS)}
