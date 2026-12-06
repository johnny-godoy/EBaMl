"""The one way to call a compiled kernel.

``ebaml.core._kernels`` is the Python module of the Rust crate ``rust/binding``. It runs the kernels of
``rust/kernels``. Each kernel is a Rust function whose Lean translation (Charon and Aeneas) refines a Lean kernel of
``proofs/kernels``, so the theorems of a proof paper hold for the code that runs (``proofs/EBaMlProofs/Kernels/``).
This module has one function for each kernel. Each function passes NumPy arrays of the dtype that the kernel reads,
and returns Python values.
"""

import numpy as np
import numpy.typing as npt

from ebaml.core import _kernels


def group_starts(score_rows: npt.NDArray[np.float64], threshold: float) -> list[int]:
    """Run kernel K1: the first bin of each group of the greedy merge of neighbouring bins.

    The refinement theorem ``group_starts_spec`` covers every array: the binding passes the ``bin_count * width``
    scores of the array, so the kernel reads no score out of bounds and does not fail.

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

    """
    return _kernels.group_starts(np.asarray(score_rows, dtype=np.float64), threshold)
