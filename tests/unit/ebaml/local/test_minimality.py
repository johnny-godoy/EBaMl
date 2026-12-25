"""Tests for the status of the claim that a set is the smallest."""

import pytest

from ebaml.local.minimality import MinimalityStatus


@pytest.mark.parametrize(
    ("status", "is_optimal"),
    [
        (MinimalityStatus.SORTING_PROOF, True),
        (MinimalityStatus.SOLVER_PROOF, True),
        (MinimalityStatus.AT_LOWER_BOUND, True),
        (MinimalityStatus.WITHIN_EXTRA_COST, False),
        (MinimalityStatus.UNPROVED, False),
        (MinimalityStatus.FLOAT_NEAR_TIE, False),
        (MinimalityStatus.INPUT_OUTSIDE_PROVED_RANGE, False),
    ],
)
def test_only_an_unproved_set_is_not_called_the_smallest(status: MinimalityStatus, *, is_optimal: bool) -> None:
    assert status.is_optimal is is_optimal


def test_the_values_of_the_statuses_are_their_names_in_lower_case() -> None:
    # the values reach the JSON of the MCP tool, so they are part of the interface
    assert {status.name.lower() == status.value for status in MinimalityStatus} == {True}
    assert len(MinimalityStatus) == 7


@pytest.mark.parametrize(
    ("certified", "in_proved_range", "status"),
    [
        (True, True, MinimalityStatus.SORTING_PROOF),
        (False, True, MinimalityStatus.FLOAT_NEAR_TIE),
        (True, False, MinimalityStatus.INPUT_OUTSIDE_PROVED_RANGE),
        (False, False, MinimalityStatus.INPUT_OUTSIDE_PROVED_RANGE),
    ],
)
def test_an_input_outside_the_proved_range_is_never_reported_as_a_near_tie(
    *,
    certified: bool,
    in_proved_range: bool,
    status: MinimalityStatus,
) -> None:
    # the near-tie check rests on an error bound that holds only in the proved range, so the range decides first
    found = MinimalityStatus.of_kernel(
        certified=certified,
        in_proved_range=in_proved_range,
        proved=MinimalityStatus.SORTING_PROOF,
    )
    assert found is status
