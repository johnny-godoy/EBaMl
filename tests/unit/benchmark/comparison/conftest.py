"""A small table and its EBM, which the scores of the comparison read."""

import numpy as np
import pytest
from benchmark.comparison.fact_cases import Problem
from benchmark.comparison.tables import Table, fit

from ebaml.core.ebm_classes import ExplainableBoostingClassifier

ROWS = 400


@pytest.fixture(scope="package")
def table() -> Table:
    generator = np.random.default_rng(0)
    income = generator.uniform(0, 100, ROWS)
    age = generator.uniform(20, 70, ROWS)
    job = generator.choice(["clerk", "nurse", "pilot"], ROWS)
    labels = (income + 20 * (job == "pilot") > 55).astype(int)
    rows = np.empty((ROWS, 3), dtype=object)
    rows[:, 0], rows[:, 1], rows[:, 2] = income, age, job
    return Table(["income", "age", "job"], rows, labels, nominal=["job"], immutable=["age"])


@pytest.fixture(scope="package")
def model(table: Table) -> ExplainableBoostingClassifier:
    # nosemgrep: ebaml-shared-fixture-fits-through-cache -- the mutation run starts no test of the benchmark
    return fit(table)


@pytest.fixture(scope="package")
def problem() -> Problem:
    generator = np.random.default_rng(0)
    rows = generator.integers(0, 10, size=(600, 3)).astype(float)
    labels = (rows[:, 1] + rows[:, 0] / 2 - rows[:, 2] > 1).astype(int)
    people = Table(["age", "income", "debt"], rows.astype(object), labels, nominal=[], immutable=["age"])
    # nosemgrep: ebaml-shared-fixture-fits-through-cache -- the mutation run starts no test of the benchmark
    return Problem.of("people", fit(people), people)
