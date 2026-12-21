"""Tests for the check of the proved range of the numbers of a kernel."""

import math

import numpy as np
import numpy.typing as npt
import pytest

from ebaml.core.exceptions import UnprovenInputWarning, UnsupportedModelError
from ebaml.core.proved_range import LARGEST_INPUT, numbers_in_proved_range

MESSAGE = "The numbers must be finite and at most 2^900 in size."
TOO_LARGE: npt.NDArray[np.float64] = np.array([1.0, 2.0**901])


@pytest.fixture
def warn_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow a kernel with a certificate to run outside the proved range."""
    monkeypatch.setenv("EBAML_UNPROVEN_INPUTS", "warn")


def test_the_proved_range_ends_at_two_to_the_900() -> None:
    assert math.log2(LARGEST_INPUT) == pytest.approx(900)


@pytest.mark.parametrize("reports_range", [True, False])
def test_numbers_inside_the_range_pass_with_no_warning(
    *,
    reports_range: bool,
    recwarn: pytest.WarningsRecorder,
) -> None:
    numbers = np.array([-LARGEST_INPUT, 0.0, 1.5, LARGEST_INPUT])
    assert numbers_in_proved_range(numbers, MESSAGE, reports_range=reports_range) is True
    assert len(recwarn) == 0


def test_no_number_passes_for_an_empty_array() -> None:
    assert numbers_in_proved_range(np.array([]), MESSAGE, reports_range=True) is True


@pytest.mark.parametrize("reports_range", [True, False])
def test_a_number_larger_than_the_range_is_an_error_by_default(*, reports_range: bool) -> None:
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        numbers_in_proved_range(TOO_LARGE, MESSAGE, reports_range=reports_range)


def test_a_negative_number_larger_than_the_range_is_an_error_by_default() -> None:
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        numbers_in_proved_range(np.array([-(2.0**901)]), MESSAGE, reports_range=True)


@pytest.mark.usefixtures("warn_mode")
def test_the_warn_mode_runs_a_kernel_with_a_certificate_and_says_that_it_is_outside_the_range() -> None:
    with pytest.warns(UnprovenInputWarning, match="has no certificate") as recorded:
        assert numbers_in_proved_range(TOO_LARGE, MESSAGE, reports_range=True) is False
    assert MESSAGE in str(recorded[0].message)


@pytest.mark.usefixtures("warn_mode")
def test_the_warn_mode_names_the_caller_as_the_source_of_the_warning() -> None:
    def caller() -> bool:
        return numbers_in_proved_range(TOO_LARGE, MESSAGE, reports_range=True)

    with pytest.warns(UnprovenInputWarning) as recorded:
        caller()
    assert recorded[0].filename == __file__


@pytest.mark.usefixtures("warn_mode")
def test_the_warn_mode_does_not_allow_a_kernel_whose_result_cannot_report_the_range() -> None:
    with pytest.raises(UnsupportedModelError, match="2\\^900"):
        numbers_in_proved_range(TOO_LARGE, MESSAGE, reports_range=False)


@pytest.mark.usefixtures("warn_mode")
@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
@pytest.mark.parametrize("reports_range", [True, False])
def test_a_number_that_is_not_finite_is_an_error_in_every_mode(bad: float, *, reports_range: bool) -> None:
    with pytest.raises(UnsupportedModelError, match="finite"):
        numbers_in_proved_range(np.array([1.0, bad]), MESSAGE, reports_range=reports_range)


def test_the_reject_mode_is_the_same_as_no_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EBAML_UNPROVEN_INPUTS", "reject")
    with pytest.raises(UnsupportedModelError):
        numbers_in_proved_range(TOO_LARGE, MESSAGE, reports_range=True)
