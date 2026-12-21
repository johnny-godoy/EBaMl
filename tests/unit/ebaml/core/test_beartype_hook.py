"""Tests for the beartype import hook module."""

import ast
from pathlib import Path
from typing import cast

import pytest
from beartype import BeartypeConf
from beartype.roar import BeartypeCallHintParamViolation

import ebaml
from ebaml.core import beartype_hook
from ebaml.core.exceptions import InvalidSettingError
from ebaml.core.settings import RuntimeTypeChecks


def test_package_init_imports_the_hook_module_before_any_other_ebaml_module() -> None:
    # A module that loads before the hook stays unchecked by beartype, so the order is the contract.
    tree = ast.parse(Path(ebaml.__file__).read_text(encoding="utf-8"))
    imported_modules = [
        node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
        for node in tree.body
        if isinstance(node, ast.Import | ast.ImportFrom)
    ]
    first_ebaml_module = next(name for name in imported_modules if name and name.startswith("ebaml"))
    assert first_ebaml_module == beartype_hook.__name__


def test_the_on_mode_raises_an_error_for_a_broken_hint() -> None:
    configuration = beartype_hook.type_check_configuration(RuntimeTypeChecks.ON)
    assert configuration is not None
    assert configuration.violation_type is None


def test_the_warn_mode_turns_a_broken_hint_into_a_user_warning() -> None:
    configuration = beartype_hook.type_check_configuration(RuntimeTypeChecks.WARN)
    assert configuration is not None
    assert configuration.violation_type is UserWarning


@pytest.mark.parametrize("mode", [RuntimeTypeChecks.ON, RuntimeTypeChecks.WARN])
def test_each_checking_mode_keeps_the_numeric_tower_and_skips_variable_checks(mode: RuntimeTypeChecks) -> None:
    configuration = beartype_hook.type_check_configuration(mode)
    assert configuration is not None
    assert configuration.is_pep484_tower is True
    assert configuration.claw_is_pep526 is False


def test_the_off_mode_has_no_configuration() -> None:
    assert beartype_hook.type_check_configuration(RuntimeTypeChecks.OFF) is None


class RecordingInstaller:
    """A fake of ``beartype_package`` that records each call."""

    def __init__(self) -> None:
        """Start with no call."""
        self.calls: list[tuple[str, BeartypeConf]] = []

    def __call__(self, name: str, conf: BeartypeConf) -> None:
        """Record the package and its configuration."""
        self.calls.append((name, conf))


@pytest.mark.parametrize("mode", [RuntimeTypeChecks.ON, RuntimeTypeChecks.WARN])
def test_a_checking_mode_installs_the_hook_for_the_package_ebaml(
    mode: RuntimeTypeChecks,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installer = RecordingInstaller()
    monkeypatch.setattr(beartype_hook, "beartype_package", installer)
    beartype_hook.install_hook(mode)
    assert [name for name, _ in installer.calls] == ["ebaml"]
    assert installer.calls[0][1] == beartype_hook.type_check_configuration(mode)


def test_the_off_mode_installs_no_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    installer = RecordingInstaller()
    monkeypatch.setattr(beartype_hook, "beartype_package", installer)
    beartype_hook.install_hook(RuntimeTypeChecks.OFF)
    assert installer.calls == []


def test_the_hook_checks_the_exceptions_that_the_settings_raise() -> None:
    # ebaml.core.settings loads before the hook. A top-level import of the exceptions there left them unchecked.
    with pytest.raises(BeartypeCallHintParamViolation):
        InvalidSettingError(cast("str", 1), "value", ["on", "off"])
