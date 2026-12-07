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


def robust_scores(
    scores: npt.NDArray[np.float64],
    deviations: npt.NDArray[np.float64],
    sign: int,
    z: float,
    *,
    towards_outcome: bool,
) -> npt.NDArray[np.float64]:
    """Run kernel K2: the score of each bin in the direction of the outcome, moved by ``z`` standard deviations.

    The score of a bin is ``sign * score - z * deviation`` with ``towards_outcome``, and ``sign * score + z *
    deviation`` without it. The refinement theorem ``robust_scores_spec`` covers every pair of arrays of one length,
    and ``robustScore_float_error`` bounds the error of each score by two roundings.

    Parameters
    ----------
    scores: npt.NDArray[np.float64]
        The score of each bin.
    deviations: npt.NDArray[np.float64]
        The standard deviation of the score of each bin.
    sign: int
        ``1`` if the outcome is the positive class, ``-1`` otherwise.
    z: float
        The number of standard deviations.
    towards_outcome: bool
        Lower the scores (what is guaranteed) instead of raising them.

    Returns
    -------
    npt.NDArray[np.float64]
        The robust score of each bin.

    """
    return _kernels.robust_scores(
        np.asarray(scores, dtype=np.float64),
        np.asarray(deviations, dtype=np.float64),
        float(sign),
        z,
        towards_outcome,
    )
