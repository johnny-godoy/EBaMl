"""The Rust kernel K1 returns the groups of the Lean kernel K1 that ebaml ships, on random scores."""

import numpy as np
import pytest
from ebaml_kernels_spike import group_starts as rust_group_starts

from ebaml.graphs.bin_groups import group_starts as lean_group_starts

SPECIAL_SHARE = 0.05
SPECIAL_SCORES = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, 5e-324, 1.7976931348623157e308])


@pytest.mark.parametrize("seed", range(200))
def test_the_rust_kernel_agrees_with_the_lean_kernel(seed: int) -> None:
    """Draw a random graph, and compare the starts of the two kernels."""
    random_generator = np.random.default_rng(seed)
    bin_count = int(random_generator.integers(0, 40))
    width = int(random_generator.integers(1, 5))
    scores = random_generator.normal(scale=random_generator.choice([1e-3, 1.0, 1e3]), size=(bin_count, width))
    special = random_generator.random(scores.shape) < SPECIAL_SHARE
    scores[special] = random_generator.choice(SPECIAL_SCORES, size=int(special.sum()))
    threshold = float(random_generator.choice([0.0, 1e-3, 0.5, 2.0, np.inf, np.nan]))
    np.testing.assert_array_equal(rust_group_starts(scores, threshold), lean_group_starts(scores, threshold))
