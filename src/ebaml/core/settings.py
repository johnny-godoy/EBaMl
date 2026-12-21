"""The settings that a user can change with an ``EBAML_*`` environment variable.

``read_settings`` reads the variables and returns a ``Settings``. A value that an argument sets always wins over a
variable, and a variable wins over the default. A variable that holds a value that EBaMl cannot read raises
``InvalidSettingError``, which names the variable and the values that it accepts. A variable that is unset or empty
keeps the default.

The module imports nothing from ``ebaml`` except the exceptions, so that ``ebaml.core.beartype_hook`` can read it
before any other module loads. This module itself loads before the hook, so beartype does not check it.

| Variable | Values | Default |
| --- | --- | --- |
| ``EBAML_RUNTIME_TYPE_CHECKS`` | ``on``, ``off``, ``warn`` | ``on`` |
| ``EBAML_AUTO_GENERATE_SDK`` | ``on``, ``off`` | ``off`` |
| ``EBAML_BAML_BIN`` | the path of the ``baml`` command | search ``PATH`` and ``~/.baml/bin`` |
| ``EBAML_UNPROVEN_INPUTS`` | ``reject``, ``warn`` | ``reject`` |
| ``EBAML_MODEL`` | ``provider/model`` | the default clients of the BAML code |
| ``EBAML_BASE_URL`` | the address of a server | the address of the provider |
| ``EBAML_LOG_LEVEL`` | ``debug``, ``info``, ``warning``, ``error``, ``critical`` | the configuration of structlog |
| ``EBAML_LOG_FORMAT`` | ``console``, ``json`` | ``console`` when the level is set |
| ``EBAML_PROGRESS`` | ``on``, ``off`` | ``off`` |
| ``EBAML_CACHE_DIR`` | a directory | ``$XDG_CACHE_HOME/ebaml``, or ``~/.cache/ebaml`` |
| ``EBAML_TOKEN_LEARNING`` | ``on``, ``off`` | ``off`` |
| ``EBAML_MAX_CONCURRENCY`` | a whole number of 1 or more | ``8`` |
| ``EBAML_MAX_RETRIES`` | a whole number of 0 or more | the retry policy of the BAML clients |
| ``EBAML_TIMEOUT_SECONDS`` | a number above 0 | the timeout of the BAML clients |
"""

import enum
import math
import os
from collections.abc import Mapping
from pathlib import Path

import attrs

from ebaml.core.exceptions import InvalidSettingError

_TRUE_WORDS = frozenset({"on", "true", "yes", "1"})
_FALSE_WORDS = frozenset({"off", "false", "no", "0"})
_FLAG_WORDS = ("on", "off")
DEFAULT_MAX_CONCURRENCY = 8
_MODEL_VARIABLE = "EBAML_MODEL"


class RuntimeTypeChecks(enum.StrEnum):
    """What ``beartype`` does with a call whose arguments or result break a type hint of ``ebaml``."""

    ON = "on"
    OFF = "off"
    WARN = "warn"


class UnprovenInputs(enum.StrEnum):
    """What a kernel does with a number outside the range that its proof covers."""

    REJECT = "reject"
    WARN = "warn"


class LogLevel(enum.IntEnum):
    """The lowest level of a log event that ``ebaml`` writes. The numbers are those of the standard library."""

    DEBUG = 10
    INFO = 20
    WARNING = 30
    ERROR = 40
    CRITICAL = 50


class LogFormat(enum.StrEnum):
    """How a log event is written."""

    CONSOLE = "console"
    JSON = "json"


@attrs.frozen
class Settings:
    """The values of the ``EBAML_*`` environment variables.

    Attributes
    ----------
    runtime_type_checks: RuntimeTypeChecks
        ``EBAML_RUNTIME_TYPE_CHECKS``. ``ON`` raises an error for a value that breaks a type hint, ``WARN`` emits a
        ``UserWarning`` for it, and ``OFF`` checks no hint. The process reads it once, when ``ebaml`` loads.
    auto_generate_sdk: bool
        ``EBAML_AUTO_GENERATE_SDK``. Whether the first call into the BAML code may run ``baml generate`` and
        ``baml toolchain use`` in a source checkout. If it is false, ``SDKUnavailableError`` lists the steps instead.
    baml_bin: str | None
        ``EBAML_BAML_BIN``. The path of the ``baml`` command. ``None`` searches ``PATH`` and ``~/.baml/bin``.
    unproven_inputs: UnprovenInputs
        ``EBAML_UNPROVEN_INPUTS``. ``REJECT`` raises an error for a number that is finite but larger than the proved
        range. ``WARN`` emits an ``UnprovenInputWarning`` and returns a result with no certificate.
    model: str | None
        ``EBAML_MODEL``. The ``"provider/model"`` of a call that sets no ``model``. ``None`` selects the default
        clients of the BAML code.
    base_url: str | None
        ``EBAML_BASE_URL``. The address of the server of that default model.
    log_level: LogLevel | None
        ``EBAML_LOG_LEVEL``. ``None`` leaves the configuration of structlog as it is.
    log_format: LogFormat | None
        ``EBAML_LOG_FORMAT``. ``None`` selects ``LogFormat.CONSOLE``. It has an effect only with a log level.
    progress: bool
        ``EBAML_PROGRESS``. The default of ``progress_bar`` of ``describe_ebm``.
    cache_dir: Path | None
        ``EBAML_CACHE_DIR``. The directory of the file of learned token weights. ``None`` selects
        ``$XDG_CACHE_HOME/ebaml``, or ``~/.cache/ebaml``.
    token_learning: bool
        ``EBAML_TOKEN_LEARNING``. Whether a call that sets no ``token_learner`` learns the token weights.
    max_concurrency: int
        ``EBAML_MAX_CONCURRENCY``. The default of ``max_concurrency`` of ``describe_ebm``.
    max_retries: int | None
        ``EBAML_MAX_RETRIES``. The retries of a failed request to the default model of ``EBAML_MODEL``. ``None``
        selects the retry policy of the BAML clients.
    timeout_seconds: float | None
        ``EBAML_TIMEOUT_SECONDS``. The time that a request to the default model of ``EBAML_MODEL`` may take. ``None``
        selects the timeout of the BAML clients.

    """

    runtime_type_checks: RuntimeTypeChecks = RuntimeTypeChecks.ON
    auto_generate_sdk: bool = False
    baml_bin: str | None = None
    unproven_inputs: UnprovenInputs = UnprovenInputs.REJECT
    model: str | None = None
    base_url: str | None = None
    log_level: LogLevel | None = None
    log_format: LogFormat | None = None
    progress: bool = False
    cache_dir: Path | None = None
    token_learning: bool = False
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY
    max_retries: int | None = None
    timeout_seconds: float | None = None


def _text(environ: Mapping[str, str], variable: str) -> str | None:
    """Read a variable.

    Returns
    -------
    str | None
        The value without the spaces around it, or ``None`` for an unset or empty variable.

    """
    return environ.get(variable, "").strip() or None


def _member[ChoiceT: enum.Enum](variable: str, text: str, choices: type[ChoiceT]) -> ChoiceT:
    """Find the member of an enum that a text names, in any case.

    Returns
    -------
    ChoiceT
        The member.

    Raises
    ------
    InvalidSettingError
        If the text names no member.

    """
    members = choices.__members__.values()
    for member in members:
        if member.name.lower() == text.lower():
            return member
    raise InvalidSettingError(variable, text, [member.name.lower() for member in members])


def _choice[ChoiceT: enum.Enum](
    environ: Mapping[str, str],
    variable: str,
    choices: type[ChoiceT],
    default: ChoiceT,
) -> ChoiceT:
    """Read a variable that names one member of an enum.

    Returns
    -------
    ChoiceT
        The member, or ``default`` for an unset variable.

    """
    text = _text(environ, variable)
    return default if text is None else _member(variable, text, choices)


def _optional_choice[ChoiceT: enum.Enum](
    environ: Mapping[str, str],
    variable: str,
    choices: type[ChoiceT],
) -> ChoiceT | None:
    """Read a variable that names one member of an enum.

    Returns
    -------
    ChoiceT | None
        The member, or ``None`` for an unset variable.

    """
    text = _text(environ, variable)
    return None if text is None else _member(variable, text, choices)


def _flag(environ: Mapping[str, str], variable: str, *, default: bool) -> bool:
    """Read a variable that holds ``on`` or ``off`` (also ``true``, ``false``, ``yes``, ``no``, ``1`` and ``0``).

    Returns
    -------
    bool
        The flag, or ``default`` for an unset variable.

    Raises
    ------
    InvalidSettingError
        If the variable holds another word.

    """
    text = _text(environ, variable)
    if text is None:
        return default
    word = text.lower()
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    raise InvalidSettingError(variable, text, _FLAG_WORDS)


def _integer(environ: Mapping[str, str], variable: str, *, at_least: int) -> int | None:
    """Read a variable that holds a whole number of at least ``at_least``.

    Returns
    -------
    int | None
        The number, or ``None`` for an unset variable.

    Raises
    ------
    InvalidSettingError
        If the variable holds no whole number, or one below ``at_least``.

    """
    text = _text(environ, variable)
    if text is None:
        return None
    try:
        number = int(text)
    except ValueError:
        number = at_least - 1
    if number < at_least:
        raise InvalidSettingError(variable, text, f"a whole number of {at_least} or more")
    return number


def _seconds(environ: Mapping[str, str], variable: str) -> float | None:
    """Read a variable that holds a finite number of seconds above zero.

    Returns
    -------
    float | None
        The number, or ``None`` for an unset variable.

    Raises
    ------
    InvalidSettingError
        If the variable holds no number, or a number that is not finite or not above zero.

    """
    text = _text(environ, variable)
    if text is None:
        return None
    try:
        number = float(text)
    except ValueError:
        number = 0.0
    if not (math.isfinite(number) and number > 0):
        raise InvalidSettingError(variable, text, "a number of seconds above 0")
    return number


def _model(environ: Mapping[str, str]) -> str | None:
    """Read ``EBAML_MODEL``, which holds ``provider/model``.

    Returns
    -------
    str | None
        The text, or ``None`` for an unset variable.

    Raises
    ------
    InvalidSettingError
        If the text has no ``/``, or its provider or model is empty.

    """
    text = _text(environ, _MODEL_VARIABLE)
    if text is None:
        return None
    provider, separator, model = text.partition("/")
    if not (separator and provider and model):
        raise InvalidSettingError(_MODEL_VARIABLE, text, "provider/model, such as openrouter/openai/gpt-4o-mini")
    return text


def read_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Read the ``EBAML_*`` environment variables.

    Parameters
    ----------
    environ: Mapping[str, str] | None
        The variables to read. ``None`` selects ``os.environ``.

    Returns
    -------
    Settings
        The values. A variable that is unset or empty keeps the default of its field.

    Examples
    --------
    A variable that holds a value that it does not accept raises ``InvalidSettingError``.

    >>> read_settings({"EBAML_RUNTIME_TYPE_CHECKS": "warn", "EBAML_MAX_CONCURRENCY": "2"}).max_concurrency
    2
    >>> read_settings({}).auto_generate_sdk
    False

    """
    # nosemgrep: ebaml-domain-does-no-io -- the one read of the process environment; the mapping keeps parsing pure
    environ = os.environ if environ is None else environ
    cache_dir = _text(environ, "EBAML_CACHE_DIR")
    max_concurrency = _integer(environ, "EBAML_MAX_CONCURRENCY", at_least=1)
    return Settings(
        runtime_type_checks=_choice(environ, "EBAML_RUNTIME_TYPE_CHECKS", RuntimeTypeChecks, RuntimeTypeChecks.ON),
        auto_generate_sdk=_flag(environ, "EBAML_AUTO_GENERATE_SDK", default=False),
        baml_bin=_text(environ, "EBAML_BAML_BIN"),
        unproven_inputs=_choice(environ, "EBAML_UNPROVEN_INPUTS", UnprovenInputs, UnprovenInputs.REJECT),
        model=_model(environ),
        base_url=_text(environ, "EBAML_BASE_URL"),
        log_level=_optional_choice(environ, "EBAML_LOG_LEVEL", LogLevel),
        log_format=_optional_choice(environ, "EBAML_LOG_FORMAT", LogFormat),
        progress=_flag(environ, "EBAML_PROGRESS", default=False),
        cache_dir=None if cache_dir is None else Path(cache_dir),
        token_learning=_flag(environ, "EBAML_TOKEN_LEARNING", default=False),
        max_concurrency=DEFAULT_MAX_CONCURRENCY if max_concurrency is None else max_concurrency,
        max_retries=_integer(environ, "EBAML_MAX_RETRIES", at_least=0),
        timeout_seconds=_seconds(environ, "EBAML_TIMEOUT_SECONDS"),
    )
