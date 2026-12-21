"""Tests for the exceptions."""

import inspect

import pytest

import ebaml
from ebaml.core import exceptions
from ebaml.core.custom_types import FeatureType
from ebaml.core.exceptions import (
    APIKeyRejectedError,
    DataFileError,
    EBaMlError,
    EBMGraphError,
    EBMGraphShapeError,
    EBMGraphSimplificationError,
    EBMGraphTokenLimitError,
    EditError,
    GraphTextError,
    HistoryError,
    InvalidInstanceError,
    InvalidOptionError,
    InvalidSettingError,
    LLMRequestError,
    MissingAPIKeyError,
    OptionRangeError,
    ProviderUnreachableError,
    RateLimitedError,
    RecourseOptionError,
    SDKUnavailableError,
    SearchLimitError,
    SelectionError,
    StaleRevisionError,
    TokenFitError,
    UnprovenInputWarning,
    UnreviewedEditError,
    UnsupportedModelError,
)

# the errors for a bad value; code that caught ValueError before they existed must still catch them
VALUE_ERRORS = [
    DataFileError,
    EBMGraphShapeError,
    EditError,
    GraphTextError,
    HistoryError,
    InvalidInstanceError,
    InvalidOptionError,
    InvalidSettingError,
    OptionRangeError,
    RecourseOptionError,
    SelectionError,
    TokenFitError,
    UnsupportedModelError,
]


def test_invalid_option_message() -> None:
    err = InvalidOptionError("x", ["a", "b"])
    assert str(err) == "Invalid option: x. Valid options are ['a', 'b']."
    assert isinstance(err, ValueError)


def test_from_enum_lists_member_names() -> None:
    err = InvalidOptionError.from_enum("bad", FeatureType)
    assert isinstance(err, InvalidOptionError)
    assert "CONTINUOUS" in str(err)
    assert "bad" in str(err)


def test_an_invalid_setting_names_the_variable_the_value_and_the_valid_values() -> None:
    error = InvalidSettingError("EBAML_LOG_LEVEL", "loud", ["debug", "info"])
    assert str(error) == "The environment variable EBAML_LOG_LEVEL holds 'loud', but it accepts debug, info."


def test_an_invalid_setting_takes_a_sentence_for_the_valid_values() -> None:
    error = InvalidSettingError("EBAML_MAX_RETRIES", "-1", "a whole number of 0 or more")
    assert str(error).endswith("but it accepts a whole number of 0 or more.")


def test_the_unproven_input_warning_is_a_user_warning_of_the_package() -> None:
    assert issubclass(UnprovenInputWarning, UserWarning)
    assert issubclass(UnprovenInputWarning, EBaMlError)


@pytest.mark.parametrize("exc", [EBMGraphSimplificationError, EBMGraphTokenLimitError, EBMGraphShapeError])
def test_graph_error_hierarchy(exc: type[Exception]) -> None:
    assert issubclass(exc, EBMGraphError)
    assert issubclass(EBMGraphError, Exception)


def test_every_error_of_the_module_derives_from_the_base_class() -> None:
    errors = [value for _, value in inspect.getmembers(exceptions, inspect.isclass) if issubclass(value, Exception)]
    assert len(errors) == 31
    assert all(issubclass(error, EBaMlError) for error in errors)


@pytest.mark.parametrize("exc", VALUE_ERRORS)
def test_an_error_for_a_bad_value_is_a_value_error(exc: type[Exception]) -> None:
    assert issubclass(exc, ValueError)


@pytest.mark.parametrize(
    "exc",
    [
        EBaMlError,
        EBMGraphError,
        EBMGraphSimplificationError,
        EBMGraphTokenLimitError,
        SearchLimitError,
        StaleRevisionError,
        UnreviewedEditError,
    ],
)
def test_an_error_that_was_not_a_value_error_stays_so(exc: type[Exception]) -> None:
    assert not issubclass(exc, ValueError)


def test_sdk_unavailable_error_is_an_import_error() -> None:
    assert issubclass(SDKUnavailableError, ImportError)
    assert not issubclass(SDKUnavailableError, ValueError)


@pytest.mark.parametrize("exc", [APIKeyRejectedError, MissingAPIKeyError, ProviderUnreachableError, RateLimitedError])
def test_a_provider_failure_is_an_llm_request_error(exc: type[Exception]) -> None:
    assert issubclass(exc, LLMRequestError)
    assert not issubclass(exc, ValueError)


def test_the_package_exports_every_error() -> None:
    errors = {name for name, value in inspect.getmembers(exceptions, inspect.isclass) if issubclass(value, Exception)}
    assert errors <= set(ebaml.__all__)


def test_the_edit_errors_form_one_family() -> None:
    assert issubclass(SelectionError, EditError)
    assert issubclass(HistoryError, EditError)
    assert issubclass(EditError, EBaMlError)
