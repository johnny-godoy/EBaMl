"""Tests of the split of a table."""

import importlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from benchmark.comparison.tables import AVX2, Table, split
from interpret import develop


def _acceleration(option: str) -> int:
    flags: int = develop.get_option(option)
    return flags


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


def test_each_worker_fits_with_avx2_so_that_every_machine_gives_the_same_model() -> None:
    # AVX-512 rounds differently, and the check of a second run then compared the scores of two different models
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        assert pool.submit(_acceleration, "acceleration").result() == AVX2


def test_the_flag_of_avx2_is_that_of_interpret() -> None:
    native = importlib.import_module("interpret.utils._native").Native
    assert native.AccelerationFlags_AVX2 == AVX2
