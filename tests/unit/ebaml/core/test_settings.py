"""Tests for the ``EBAML_*`` settings."""

import math
from pathlib import Path

import pytest

from ebaml.core.exceptions import InvalidSettingError
from ebaml.core.settings import (
    DEFAULT_MAX_CONCURRENCY,
    LogFormat,
    LogLevel,
    RuntimeTypeChecks,
    Settings,
    UnprovenInputs,
    read_settings,
)


def test_an_empty_environment_gives_the_defaults() -> None:
    assert read_settings({}) == Settings()


def test_the_defaults_are_the_safe_choices() -> None:
    settings = Settings()
    assert settings.runtime_type_checks is RuntimeTypeChecks.ON
    assert settings.auto_generate_sdk is False
    assert settings.unproven_inputs is UnprovenInputs.REJECT
    assert settings.progress is False
    assert settings.token_learning is False
    assert settings.max_concurrency == DEFAULT_MAX_CONCURRENCY == 8
    assert (settings.model, settings.base_url, settings.baml_bin, settings.cache_dir) == (None, None, None, None)
    assert (settings.log_level, settings.log_format) == (None, None)
    assert (settings.max_retries, settings.timeout_seconds) == (None, None)


def test_the_process_environment_is_the_default_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EBAML_PROGRESS", "on")
    assert read_settings().progress is True
    monkeypatch.delenv("EBAML_PROGRESS")
    assert read_settings().progress is False


@pytest.mark.parametrize("variable", ["EBAML_PROGRESS", "EBAML_MODEL", "EBAML_LOG_LEVEL", "EBAML_MAX_CONCURRENCY"])
@pytest.mark.parametrize("blank", ["", "   "])
def test_an_empty_variable_keeps_the_default(variable: str, blank: str) -> None:
    assert read_settings({variable: blank}) == Settings()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("on", RuntimeTypeChecks.ON),
        ("off", RuntimeTypeChecks.OFF),
        ("warn", RuntimeTypeChecks.WARN),
        ("OFF", RuntimeTypeChecks.OFF),
        (" Warn ", RuntimeTypeChecks.WARN),
    ],
)
def test_the_runtime_type_checks_read_each_mode(text: str, expected: RuntimeTypeChecks) -> None:
    assert read_settings({"EBAML_RUNTIME_TYPE_CHECKS": text}).runtime_type_checks is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("reject", UnprovenInputs.REJECT), ("warn", UnprovenInputs.WARN), ("WARN", UnprovenInputs.WARN)],
)
def test_the_unproven_inputs_read_each_mode(text: str, expected: UnprovenInputs) -> None:
    assert read_settings({"EBAML_UNPROVEN_INPUTS": text}).unproven_inputs is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("debug", LogLevel.DEBUG),
        ("info", LogLevel.INFO),
        ("Warning", LogLevel.WARNING),
        ("error", LogLevel.ERROR),
        ("CRITICAL", LogLevel.CRITICAL),
    ],
)
def test_the_log_level_reads_each_level(text: str, expected: LogLevel) -> None:
    assert read_settings({"EBAML_LOG_LEVEL": text}).log_level is expected


def test_the_log_levels_have_the_numbers_of_the_standard_library() -> None:
    assert [level.value for level in LogLevel] == [10, 20, 30, 40, 50]


@pytest.mark.parametrize(("text", "expected"), [("console", LogFormat.CONSOLE), ("JSON", LogFormat.JSON)])
def test_the_log_format_reads_each_format(text: str, expected: LogFormat) -> None:
    assert read_settings({"EBAML_LOG_FORMAT": text}).log_format is expected


FLAGS = ["auto_generate_sdk", "progress", "token_learning"]


@pytest.mark.parametrize("variable", FLAGS)
@pytest.mark.parametrize("text", ["on", "ON", "true", "yes", "1"])
def test_each_flag_reads_the_words_for_on(variable: str, text: str) -> None:
    assert getattr(read_settings({"EBAML_" + variable.upper(): text}), variable) is True


@pytest.mark.parametrize("variable", FLAGS)
@pytest.mark.parametrize("text", ["off", "False", "no", "0"])
def test_each_flag_reads_the_words_for_off(variable: str, text: str) -> None:
    assert getattr(read_settings({"EBAML_" + variable.upper(): text}), variable) is False


def test_an_on_flag_does_not_turn_on_another_flag() -> None:
    settings = read_settings({"EBAML_PROGRESS": "on"})
    assert (settings.progress, settings.auto_generate_sdk, settings.token_learning) == (True, False, False)


def test_the_text_variables_keep_their_text_without_the_spaces_around_it() -> None:
    settings = read_settings({"EBAML_BAML_BIN": " /opt/baml ", "EBAML_BASE_URL": "http://localhost:8080/v1 "})
    assert settings.baml_bin == "/opt/baml"
    assert settings.base_url == "http://localhost:8080/v1"


def test_the_cache_directory_is_a_path() -> None:
    assert read_settings({"EBAML_CACHE_DIR": "/var/cache/x"}).cache_dir == Path("/var/cache/x")


def test_the_model_keeps_the_provider_and_the_model_with_its_own_slashes() -> None:
    assert read_settings({"EBAML_MODEL": "openrouter/openai/gpt-4o-mini"}).model == "openrouter/openai/gpt-4o-mini"


@pytest.mark.parametrize("text", ["gpt-4o", "/model", "openai/"])
def test_a_model_without_a_provider_or_a_model_is_an_error(text: str) -> None:
    with pytest.raises(InvalidSettingError, match="EBAML_MODEL") as caught:
        read_settings({"EBAML_MODEL": text})
    assert "provider/model" in str(caught.value)


@pytest.mark.parametrize(("text", "expected"), [("1", 1), ("16", 16), (" 3 ", 3)])
def test_the_concurrency_reads_a_whole_number(text: str, expected: int) -> None:
    assert read_settings({"EBAML_MAX_CONCURRENCY": text}).max_concurrency == expected


@pytest.mark.parametrize("text", ["0", "-1", "2.5", "many"])
def test_a_concurrency_below_one_or_not_whole_is_an_error(text: str) -> None:
    with pytest.raises(InvalidSettingError, match="EBAML_MAX_CONCURRENCY") as caught:
        read_settings({"EBAML_MAX_CONCURRENCY": text})
    assert "1 or more" in str(caught.value)


@pytest.mark.parametrize(("text", "expected"), [("0", 0), ("3", 3)])
def test_the_retries_read_zero_or_more(text: str, expected: int) -> None:
    assert read_settings({"EBAML_MAX_RETRIES": text}).max_retries == expected


@pytest.mark.parametrize("text", ["-1", "1.5", "some"])
def test_a_negative_or_fractional_retry_count_is_an_error(text: str) -> None:
    with pytest.raises(InvalidSettingError, match="EBAML_MAX_RETRIES") as caught:
        read_settings({"EBAML_MAX_RETRIES": text})
    assert "0 or more" in str(caught.value)


@pytest.mark.parametrize(("text", "expected"), [("30", 30.0), ("0.5", 0.5), ("1e2", 100.0)])
def test_the_timeout_reads_seconds_above_zero(text: str, expected: float) -> None:
    assert math.isclose(read_settings({"EBAML_TIMEOUT_SECONDS": text}).timeout_seconds or 0.0, expected)


@pytest.mark.parametrize("text", ["0", "-5", "inf", "nan", "soon"])
def test_a_timeout_that_is_not_a_finite_positive_number_is_an_error(text: str) -> None:
    with pytest.raises(InvalidSettingError, match="EBAML_TIMEOUT_SECONDS") as caught:
        read_settings({"EBAML_TIMEOUT_SECONDS": text})
    assert "above 0" in str(caught.value)


@pytest.mark.parametrize(
    ("variable", "valid"),
    [
        ("EBAML_RUNTIME_TYPE_CHECKS", ["on", "off", "warn"]),
        ("EBAML_UNPROVEN_INPUTS", ["reject", "warn"]),
        ("EBAML_LOG_LEVEL", ["debug", "info", "warning", "error", "critical"]),
        ("EBAML_LOG_FORMAT", ["console", "json"]),
        ("EBAML_AUTO_GENERATE_SDK", ["on", "off"]),
        ("EBAML_PROGRESS", ["on", "off"]),
        ("EBAML_TOKEN_LEARNING", ["on", "off"]),
    ],
)
def test_an_unknown_word_names_the_variable_the_word_and_the_valid_words(variable: str, valid: list[str]) -> None:
    with pytest.raises(InvalidSettingError) as caught:
        read_settings({variable: "maybe"})
    message = str(caught.value)
    assert variable in message
    assert "'maybe'" in message
    assert ", ".join(valid) in message


def test_an_invalid_setting_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="EBAML_PROGRESS"):
        read_settings({"EBAML_PROGRESS": "sometimes"})


def test_one_valid_variable_does_not_hide_an_invalid_one() -> None:
    with pytest.raises(InvalidSettingError, match="EBAML_LOG_FORMAT"):
        read_settings({"EBAML_PROGRESS": "on", "EBAML_LOG_FORMAT": "xml"})
