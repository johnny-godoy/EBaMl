"""Tests for the log configuration of the ``EBAML_LOG_*`` variables."""

from collections.abc import Iterator

import attrs
import msgspec
import pytest
import structlog

from ebaml.core.log_setup import configure_logging
from ebaml.core.settings import LogFormat, LogLevel, Settings, read_settings

pytestmark: pytest.MarkDecorator = pytest.mark.usefixtures("_restore_structlog")


@pytest.fixture
def _restore_structlog() -> Iterator[None]:
    saved = structlog.get_config().copy()
    yield
    structlog.configure(**saved)


def _settings(*, level: LogLevel | None = None, log_format: LogFormat | None = None) -> Settings:
    return attrs.evolve(read_settings({}), log_level=level, log_format=log_format)


def test_no_variable_leaves_structlog_unchanged() -> None:
    before = structlog.get_config().copy()
    assert configure_logging(_settings()) is False
    assert structlog.get_config() == before


@pytest.mark.parametrize(
    ("level", "shown"),
    [
        (LogLevel.DEBUG, ["debug", "info", "warning", "error"]),
        (LogLevel.INFO, ["info", "warning", "error"]),
        (LogLevel.WARNING, ["warning", "error"]),
        (LogLevel.ERROR, ["error"]),
    ],
)
def test_each_level_filters_the_events_below_it(
    level: LogLevel,
    shown: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert configure_logging(_settings(level=level, log_format=LogFormat.JSON)) is True
    logger = structlog.get_logger("probe")
    for name in ("debug", "info", "warning", "error"):
        getattr(logger, name)(f"event_{name}")
    events = [msgspec.json.decode(line)["event"] for line in capsys.readouterr().err.splitlines()]
    assert events == [f"event_{name}" for name in shown]


def test_json_format_writes_one_object_for_each_event_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(_settings(log_format=LogFormat.JSON))
    structlog.get_logger("probe").info("usage", tokens=3, graph=object)
    captured = capsys.readouterr()
    record = msgspec.json.decode(captured.err)
    assert (captured.out, record["event"], record["tokens"], record["level"]) == ("", "usage", 3, "info")
    assert record["graph"] == repr(object)
    assert "timestamp" in record


def test_console_format_writes_readable_text_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(_settings(log_format=LogFormat.CONSOLE))
    structlog.get_logger("probe").info("usage", tokens=3)
    captured = capsys.readouterr()
    assert not captured.out
    assert "usage" in captured.err
    assert "tokens" in captured.err
    assert not captured.err.lstrip().startswith("{")


def test_a_level_alone_keeps_the_console_format(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(_settings(level=LogLevel.WARNING))
    logger = structlog.get_logger("probe")
    logger.info("hidden_event")
    logger.warning("shown_event")
    err = capsys.readouterr().err
    assert "shown_event" in err
    assert "hidden_event" not in err


def test_a_format_alone_keeps_every_level(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(_settings(log_format=LogFormat.JSON))
    structlog.get_logger("probe").debug("deep_event")
    assert msgspec.json.decode(capsys.readouterr().err)["event"] == "deep_event"


def test_settings_come_from_the_environment_by_default(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("EBAML_LOG_FORMAT", "json")
    assert configure_logging() is True
    structlog.get_logger("probe").info("from_environment")
    assert msgspec.json.decode(capsys.readouterr().err)["event"] == "from_environment"
