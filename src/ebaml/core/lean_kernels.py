"""The one way to call a compiled Lean kernel.

``ebaml.core._kernels`` is a cffi module that runs the kernels of ``proofs/kernels`` (``EBaMlKernels``). Each kernel
is a function of Lean code whose instance at the real numbers meets the theorems of a proof paper. This module starts
the Lean runtime once, and it has one function for each kernel. Each function takes NumPy arrays, passes their buffers
to the C shim of ``native/ebaml_kernels.c``, and returns Python values. No Lean object leaves the shim.

The C shim registers each new thread with the Lean runtime before its first call, so the functions are safe to call
from several threads.
"""

import threading
from typing import cast

import numpy as np
import numpy.typing as npt

from ebaml.core import _kernels
from ebaml.core.exceptions import KernelError

_START_LOCK = threading.Lock()
_started = False


def _start() -> None:
    """Start the Lean runtime and the kernel library, once for the process.

    Raises
    ------
    KernelError
        If the initializer of the kernel library fails.

    """
    global _started  # ruff: ignore[global-statement] -- the runtime of the process starts once, and this flag records it
    with _START_LOCK:
        if _started:
            return
        if _kernels.lib.ebaml_kernels_start() != 0:
            msg = "The Lean kernel library failed to start."
            raise KernelError(msg)
        _started = True


def group_starts(score_rows: npt.NDArray[np.float64], threshold: float) -> list[int]:
    """Run kernel K1: the first bin of each group of the greedy merge of neighbouring bins.

    Parameters
    ----------
    score_rows: npt.NDArray[np.float64]
        The scores, one row for each bin and one column for each class.
    threshold: float
        The largest change of a score inside a group.

    Returns
    -------
    list[int]
        The index of the first bin of each group, in order.

    Raises
    ------
    KernelError
        If the shim rejects the call.

    """
    _start()
    scores = np.ascontiguousarray(score_rows, dtype=np.float64)
    bin_count, width = scores.shape
    starts = np.empty(bin_count, dtype=np.uintp)
    group_count = _kernels.lib.ebaml_kernel_group_starts(
        _kernels.ffi.from_buffer("double[]", scores),
        bin_count,
        width,
        threshold,
        _kernels.ffi.from_buffer("size_t[]", starts),
        bin_count,
    )
    if group_count < 0:
        msg = f"Kernel K1 rejected a call with {bin_count} bins."
        raise KernelError(msg)
    return cast("list[int]", starts[:group_count].tolist())
