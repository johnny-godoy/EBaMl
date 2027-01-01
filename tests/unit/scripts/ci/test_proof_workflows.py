"""Tests of the workflows of the proofs, which the ruleset requires and a pull request can skip."""

from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[4] / ".github" / "workflows"


def read(file_name: str) -> dict[Any, Any]:
    """Read a workflow.

    Returns
    -------
    dict[Any, Any]
        The parsed workflow.

    """
    workflow: dict[Any, Any] = yaml.safe_load((WORKFLOWS / file_name).read_text(encoding="utf-8"))
    return workflow


@pytest.mark.parametrize("file_name", ["proofs.yml", "verification.yml"])
def test_a_pull_request_and_a_push_run_the_proofs_for_the_same_paths(file_name: str) -> None:
    workflow = read(file_name)
    (step,) = workflow["jobs"]["changes"]["steps"]
    (paths,) = yaml.safe_load(step["with"]["filters"]).values()

    assert paths == workflow[True]["push"]["paths"]  # PyYAML reads the key `on` as True


@pytest.mark.parametrize("file_name", ["proofs.yml", "verification.yml"])
def test_a_failed_path_filter_runs_the_proofs(file_name: str) -> None:
    """GitHub counts a skipped job as a pass, so only the answer "false" may skip a required job."""
    workflow = read(file_name)
    (output,) = workflow["jobs"]["changes"]["outputs"]
    conditions = {job["if"] for job_id, job in workflow["jobs"].items() if job_id != "changes"}

    assert conditions == {f"${{{{ !cancelled() && needs.changes.outputs.{output} != 'false' }}}}"}
