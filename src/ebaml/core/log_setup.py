"""Configure the log of ``ebaml`` from ``EBAML_LOG_LEVEL`` and ``EBAML_LOG_FORMAT``.

``ebaml`` writes its events with structlog and leaves the configuration to the application. This module changes the
global configuration of structlog only when one of the two variables is set, and ``import ebaml`` calls it. With no
variable, the import changes nothing. The events go to the error stream, so that the output of a program stays clean.
"""

import sys

import structlog

from ebaml.core.json_codec import to_json
from ebaml.core.settings import LogFormat, Settings, read_settings

_SCALARS = (str, int, float, bool, type(None))


def _json_line(
    _logger: structlog.typing.WrappedLogger,
    _method_name: str,
    event_dict: structlog.typing.EventDict,
) -> str:
    """Write one event as a line of JSON. A value that JSON cannot hold becomes its ``repr``.

    Returns
    -------
    str
        The JSON text.

    """
    safe = {name: value if isinstance(value, _SCALARS) else repr(value) for name, value in event_dict.items()}
    return to_json(safe).decode()


def _processors(log_format: LogFormat) -> list[structlog.typing.Processor]:
    """Build the processors of structlog for a format.

    Returns
    -------
    list[structlog.typing.Processor]
        The processors: the level and the time, then the renderer of the format.

    """
    shared: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
    ]
    if log_format is LogFormat.JSON:
        return [
            *shared,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            _json_line,
        ]
    return [
        *shared,
        structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S"),
        structlog.processors.StackInfoRenderer(),
        structlog.dev.set_exc_info,
        structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty()),
    ]


def configure_logging(settings: Settings | None = None) -> bool:
    """Apply the log level and the log format of the settings to structlog.

    Parameters
    ----------
    settings: Settings | None
        The settings. ``None`` reads the ``EBAML_*`` environment variables.

    Returns
    -------
    bool
        ``True`` if the function changed the configuration of structlog. ``False`` if neither variable is set.

    """
    settings = settings or read_settings()
    if settings.log_level is None and settings.log_format is None:
        return False
    processors = _processors(settings.log_format or LogFormat.CONSOLE)
    logger_factory = structlog.PrintLoggerFactory(file=sys.stderr)
    if settings.log_level is None:
        structlog.configure(processors=processors, logger_factory=logger_factory)
    else:
        structlog.configure(
            processors=processors,
            logger_factory=logger_factory,
            wrapper_class=structlog.make_filtering_bound_logger(int(settings.log_level)),
        )
    return True


configure_logging()
