"""Tests of the split of a table."""

import numpy as np
from benchmark.comparison.tables import Table, split


def test_the_split_uses_each_row_once(table: Table) -> None:
    parts = split(table)
    incomes = np.concatenate([parts.training.rows[:, 0], parts.test.rows[:, 0]])
    assert sorted(incomes.tolist()) == sorted(table.rows[:, 0].tolist())


def test_the_split_leaves_out_a_test_row_with_a_category_that_the_training_rows_lack(table: Table) -> None:
    first_test_row = int(np.random.default_rng(0).permutation(len(table.labels))[0])
    rows = table.rows.copy()
    rows[first_test_row, 2] = "judge"
    changed = Table(table.names, rows, table.labels, table.nominal, table.immutable)
    assert "judge" not in split(changed).test.rows[:, 2]
    assert len(split(changed).test.labels) == len(split(table).test.labels) - 1
