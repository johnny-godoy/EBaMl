"""The groups of neighbouring bins that ``EBMGraph.simplify`` merges.

The merge is greedy. The first bin opens a group. Each next bin joins the open group if no score of the bin differs
from the score of the first bin of the group by more than the threshold, and opens a new group otherwise. The merge
runs as kernel K1 of the Rust kernels, whose Lean translation refines the Lean kernel K1. The paper
``proofs/papers/graph-simplification`` proves its structure and links the floating-point test to the test on the real
numbers.
"""

import numpy as np
import numpy.typing as npt

from ebaml.core import kernels


def group_starts(score_rows: npt.NDArray[np.float64], threshold: float) -> list[int]:
    """Find the first bin of each group that the greedy merge makes.

    A score that is NaN differs from every score, so a bin with a NaN score in any class opens a group, and the next
    bin opens a group too.

    Parameters
    ----------
    score_rows: npt.NDArray[np.float64]
        The scores, one row for each bin and one column for each class. A graph with one score has one column.
    threshold: float
        The largest change of a score inside a group.

    Returns
    -------
    list[int]
        The index of the first bin of each group, in order. The first entry is 0, and group ``k`` ends where group
        ``k + 1`` starts.

    Examples
    --------
    >>> group_starts(np.array([[0.0], [0.1], [1.0], [1.05]]), 0.2)
    [0, 2]

    """
    return kernels.group_starts(score_rows, threshold)
