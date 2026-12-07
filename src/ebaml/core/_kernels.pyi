# Types of the Python module ebaml.core._kernels, which maturin builds from the Rust crate rust/binding.

import numpy as np
import numpy.typing as npt

def group_starts(score_rows: npt.NDArray[np.float64], threshold: float) -> list[int]: ...
def robust_scores(
    scores: npt.NDArray[np.float64],
    deviations: npt.NDArray[np.float64],
    sign: float,
    z: float,
    towards_outcome: bool,
) -> npt.NDArray[np.float64]: ...
