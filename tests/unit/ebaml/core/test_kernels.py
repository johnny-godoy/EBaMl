"""Tests of the binding of the compiled kernels."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ebaml.core import kernels


def _starts_from_threads(rows: np.ndarray, call_count: int) -> list[list[int]]:
    """Run the kernel of the groups ``call_count`` times in a pool of threads.

    Returns
    -------
    list[list[int]]
        The starts of each call.

    """
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(kernels.group_starts, rows, 0.5) for _ in range(call_count)]
        return [future.result() for future in futures]


def test_the_kernel_of_the_groups_returns_the_first_bin_of_each_group() -> None:
    assert kernels.group_starts(np.array([[0.0], [0.1], [1.0], [1.05]]), 0.2) == [0, 2]


def test_the_kernel_of_the_groups_returns_no_group_for_no_bin() -> None:
    assert kernels.group_starts(np.empty((0, 1)), 0.2) == []


def test_the_kernel_reads_an_array_that_is_not_contiguous() -> None:
    rows = np.array([[0.0, 9.0], [0.1, 9.0], [1.0, 9.0]])[:, :1]
    assert kernels.group_starts(rows, 0.2) == [0, 2]


def test_the_kernel_reads_an_array_in_fortran_order() -> None:
    rows = np.asfortranarray([[0.0, 5.0], [0.1, 5.0], [3.0, 5.0]])
    assert kernels.group_starts(rows, 0.2) == [0, 2]


def test_the_kernel_of_the_groups_opens_a_group_at_a_nan_and_after_it() -> None:
    assert kernels.group_starts(np.array([[0.0], [np.nan], [0.0]]), 1.0) == [0, 1, 2]


def test_the_kernels_give_the_same_groups_from_many_threads() -> None:
    rows = np.random.default_rng(0).normal(size=(64, 3))
    expected = kernels.group_starts(rows, 0.5)
    assert _starts_from_threads(rows, 200) == [expected] * 200
