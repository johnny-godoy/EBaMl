"""Integration tests of the MCP workloads of the performance benchmark, run against a small stand-in model."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from benchmark.performance.mcp_workloads import MODEL, mcp_workloads
from benchmark.performance.models import FittedModel, TrainingSet
from benchmark.performance.workload_types import Context, Workload

from ebaml import ModelOptions
from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from tests.conftest import FakeLLM

ROW_COUNT = 200


@pytest.fixture(scope="module")
def stand_in() -> FittedModel:
    """Fit a small model with the feature ``age``, in place of the Titanic model that needs a download.

    Returns
    -------
    FittedModel
        The EBM and its data.

    """
    random_generator = np.random.default_rng(0)
    features = pl.DataFrame(
        {"age": random_generator.uniform(1, 80, ROW_COUNT), "fare": random_generator.normal(size=ROW_COUNT)},
    )
    target = (features["age"].to_numpy() + 10 * random_generator.normal(size=ROW_COUNT) > 40).astype(np.int8)
    ebm = ExplainableBoostingClassifier(interactions=0, outer_bags=2, random_state=0)
    ebm.fit(features.to_pandas(), target)
    return FittedModel(MODEL, ebm, TrainingSet(features, target))


@pytest.fixture
def context(
    stand_in: FittedModel,
    fake_llm: FakeLLM,
    llm_model: ModelOptions,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Context:
    """Build the context of a run with the stand-in model in place of the saved one.

    Returns
    -------
    Context
        The context, whose model ``titanic`` is the stand-in.

    """

    def load_stand_in(_name: str, _model_dir: Path) -> FittedModel:
        return stand_in

    monkeypatch.setattr("benchmark.performance.workload_types.load_model", load_stand_in)
    run_context = Context(tmp_path / "models", fake_llm, llm_model, tmp_path / "work")
    run_context.work_dir.mkdir()
    return run_context


@pytest.mark.parametrize("workload", mcp_workloads(), ids=lambda workload: workload.name)
def test_each_mcp_workload_runs_one_round_without_a_tool_error(workload: Workload, context: Context) -> None:
    # The performance job alone runs the workloads, so a call that the server rejects (a renamed argument) failed
    # only there. A round raises RuntimeError when a tool answers with an error.
    measured = workload.prepare(context)
    arguments, keywords = measured.setup() if measured.setup else ((), {})
    measured.run(*arguments, **keywords)
