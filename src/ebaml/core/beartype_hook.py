"""Install the beartype import hook for the ``ebaml`` package.

``ebaml/__init__.py`` imports this module before any other submodule. The import hook then checks the type hints of
every module that loads after it. ``EBAML_RUNTIME_TYPE_CHECKS`` chooses what happens when a value breaks a hint:
``on`` (the default) raises an error, ``warn`` emits a ``UserWarning`` and runs the call, and ``off`` installs no hook.
The process reads the variable once, when ``ebaml`` loads.
"""

from beartype import BeartypeConf
from beartype.claw import beartype_package

from ebaml.core.settings import RuntimeTypeChecks, read_settings


def type_check_configuration(mode: RuntimeTypeChecks) -> BeartypeConf | None:
    """Build the beartype configuration for a mode.

    The numeric tower lets an int satisfy a float hint, as PEP 484 says. Checking annotated variables is off, because
    structlog's lazy logger proxy does not match its own logger type.

    Parameters
    ----------
    mode: RuntimeTypeChecks
        What a broken hint does.

    Returns
    -------
    BeartypeConf | None
        The configuration, or ``None`` for ``RuntimeTypeChecks.OFF``, which checks nothing.

    """
    if mode is RuntimeTypeChecks.OFF:
        return None
    violation_type = UserWarning if mode is RuntimeTypeChecks.WARN else None
    return BeartypeConf(is_pep484_tower=True, claw_is_pep526=False, violation_type=violation_type)


def install_hook(mode: RuntimeTypeChecks) -> None:
    """Install the import hook for the modules of ``ebaml`` that load after this call.

    Parameters
    ----------
    mode: RuntimeTypeChecks
        What a broken hint does. ``RuntimeTypeChecks.OFF`` installs no hook.

    """
    configuration = type_check_configuration(mode)
    if configuration is not None:
        beartype_package("ebaml", conf=configuration)


install_hook(read_settings().runtime_type_checks)
