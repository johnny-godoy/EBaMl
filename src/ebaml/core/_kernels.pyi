# Types of the Python module ebaml.core._kernels, which maturin builds from the Rust crate rust/binding.

import numpy as np
import numpy.typing as npt

class Features:
    def __init__(
        self,
        scores: npt.NDArray[np.float64],
        deviations: npt.NDArray[np.float64],
        allowed: npt.NDArray[np.bool_],
        starts: npt.NDArray[np.uintp],
        instance_bins: npt.NDArray[np.uintp],
    ) -> None: ...

def group_starts(score_rows: npt.NDArray[np.float64], threshold: float) -> list[int]: ...
def robust_scores(
    scores: npt.NDArray[np.float64],
    deviations: npt.NDArray[np.float64],
    sign: float,
    deviation_weight: float,
    towards_outcome: bool,
) -> npt.NDArray[np.float64]: ...
def threshold_search(
    features: Features,
    sign: float,
    deviation_weight: float,
    offset: float,
    towards_outcome: bool,
    first: int,
    slack: float,
    floor: float,
) -> tuple[  # nosemgrep: ebaml-return-attrs-not-container -- PyO3 returns a tuple; ThresholdAnswer wraps it
    list[int],
    list[int],
    bool,
    int,
    float,
    bool,
]: ...
def gain_table(
    features: Features,
    sign: float,
    deviation_weight: float,
    offset: float,
) -> tuple[  # nosemgrep: ebaml-return-attrs-not-container -- PyO3 returns a tuple; MarginGains wraps it
    float,
    list[float],
    float,
]: ...
def alternative_gains(
    features: Features,
    sign: float,
    deviation_weight: float,
    offset: float,
    towards_outcome: bool,
) -> tuple[  # nosemgrep: ebaml-return-attrs-not-container -- PyO3 returns a tuple; MarginAlternatives wraps it
    float,
    list[float],
    float,
]: ...
def smallest_margin(
    found: list[bool],
    counts: list[int],
    certified: list[bool],
) -> tuple[  # nosemgrep: ebaml-return-attrs-not-container -- PyO3 returns a tuple; MarginChoice wraps it
    bool,
    int,
    bool,
]: ...
def margin_view(
    winner_scores: npt.NDArray[np.float64],
    rival_scores: npt.NDArray[np.float64],
    winner_deviations: npt.NDArray[np.float64],
    rival_deviations: npt.NDArray[np.float64],
) -> tuple[  # nosemgrep: ebaml-return-attrs-not-container -- PyO3 returns a tuple; MarginView wraps it
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]: ...
def cover_check(
    worst: npt.NDArray[np.float64],
    gains: npt.NDArray[np.float64],
    choices: list[int],
    slack: float,
    floor: float,
) -> tuple[  # nosemgrep: ebaml-return-attrs-not-container -- PyO3 returns a tuple; CoverCheck wraps it
    npt.NDArray[np.float64],
    bool,
    bool,
    float,
]: ...
def prune_cover(
    worst: npt.NDArray[np.float64],
    gains: npt.NDArray[np.float64],
    choices: list[int],
) -> list[int]: ...
def reduce_cover(gains: npt.NDArray[np.float64], bounds: list[int]) -> list[int]: ...
def cover_status(size: int, lower_bound: int, *, by_size: bool, proved: bool, certified: bool) -> int: ...
def cost_bound(count: float, cheapest: float) -> float: ...
def scaled_rows(gains: npt.NDArray[np.float64], scales: list[float], noise: float) -> list[list[float]]: ...
def scaled_needs(worst: list[float], scales: list[float], epsilon: float) -> list[float]: ...
def picked(values: list[float], threshold: float) -> list[int]: ...
def exclude_bins(reachable: list[bool], used: list[int]) -> list[bool]: ...
def centre_scores(scores: npt.NDArray[np.float64]) -> list[list[float]]: ...
