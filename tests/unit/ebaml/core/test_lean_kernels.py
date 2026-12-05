"""Tests of the binding of the compiled Lean kernels."""

from collections.abc import Buffer
from concurrent.futures import ThreadPoolExecutor

import attrs
import numpy as np
import pytest

from ebaml.core import lean_kernels
from ebaml.core.exceptions import KernelError


@attrs.define
class _FakeFFI:
    """An ``ffi`` that passes each buffer on, because the fake shim reads none."""

    @staticmethod
    def from_buffer(_cdecl: str, python_buffer: Buffer) -> Buffer:
        return python_buffer


@attrs.define
class _FakeLib:
    """A shim that returns fixed codes and counts the starts of the runtime."""

    start_code: int
    group_count: int
    start_count: int = 0

    def ebaml_kernels_start(self) -> int:
        self.start_count += 1
        return self.start_code

    def ebaml_kernel_group_starts(self, *_arguments: Buffer | float) -> int:
        return self.group_count


@attrs.frozen
class _FakeModule:
    """A cffi module with a fake shim."""

    lib: _FakeLib
    ffi: _FakeFFI = attrs.field(factory=_FakeFFI)


def _starts_from_threads(rows: np.ndarray, call_count: int) -> list[list[int]]:
    """Run the kernel of the groups ``call_count`` times in a pool of threads.

    Returns
    -------
    list[list[int]]
        The starts of each call.

    """
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(lean_kernels.group_starts, rows, 0.5) for _ in range(call_count)]
        return [future.result() for future in futures]


def test_the_kernel_of_the_groups_returns_the_first_bin_of_each_group() -> None:
    assert lean_kernels.group_starts(np.array([[0.0], [0.1], [1.0], [1.05]]), 0.2) == [0, 2]


def test_the_kernel_of_the_groups_returns_no_group_for_no_bin() -> None:
    assert lean_kernels.group_starts(np.empty((0, 1)), 0.2) == []


def test_the_kernel_reads_an_array_that_is_not_contiguous() -> None:
    rows = np.array([[0.0, 9.0], [0.1, 9.0], [1.0, 9.0]])[:, :1]
    assert lean_kernels.group_starts(rows, 0.2) == [0, 2]


def test_the_kernels_give_the_same_groups_from_many_threads() -> None:
    rows = np.random.default_rng(0).normal(size=(64, 3))
    expected = lean_kernels.group_starts(rows, 0.5)
    assert _starts_from_threads(rows, 200) == [expected] * 200


def test_a_failed_start_of_the_runtime_raises_a_kernel_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lean_kernels, "_kernels", _FakeModule(_FakeLib(start_code=1, group_count=0)))
    monkeypatch.setattr(lean_kernels, "_started", False)
    with pytest.raises(KernelError, match="failed to start"):
        lean_kernels.group_starts(np.zeros((2, 1)), 0.1)


def test_a_call_that_the_shim_rejects_raises_a_kernel_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lean_kernels, "_kernels", _FakeModule(_FakeLib(start_code=0, group_count=-1)))
    with pytest.raises(KernelError, match="rejected a call with 2 bins"):
        lean_kernels.group_starts(np.zeros((2, 1)), 0.1)


def test_the_runtime_starts_once_for_many_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    lib = _FakeLib(start_code=0, group_count=0)
    monkeypatch.setattr(lean_kernels, "_kernels", _FakeModule(lib))
    monkeypatch.setattr(lean_kernels, "_started", False)
    for _ in range(3):
        lean_kernels.group_starts(np.zeros((1, 1)), 0.1)
    assert lib.start_count == 1
