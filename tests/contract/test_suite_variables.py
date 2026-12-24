"""The test suites read the variables that the contributor guide documents."""

import os
import re
from pathlib import Path

import pytest

from tests.conftest import pytest_configure

GUIDE = Path(__file__).parents[2] / "CONTRIBUTING.md"
DOCUMENTED: list[str] = sorted(set(re.findall(r"EBAML_[A-Z_]+", GUIDE.read_text())))


@pytest.mark.parametrize("name", DOCUMENTED)
def test_a_documented_variable_of_the_suites_survives_the_start_of_pytest(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    # the site tests ignored EBAML_CHROMIUM, because the start of pytest removed it
    monkeypatch.setenv(name, "a value of the shell")
    pytest_configure()
    assert os.environ[name] == "a value of the shell"


def test_a_setting_of_the_package_does_not_reach_the_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EBAML_AUTO_GENERATE_SDK", "on")
    pytest_configure()
    assert "EBAML_AUTO_GENERATE_SDK" not in os.environ
