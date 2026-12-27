"""Tests of the command of the comparison."""

from typing import get_args

import pytest
from benchmark.comparison import command
from benchmark.comparison.command import MODULES, OFFLINE_SUITES, Suite
from benchmark.comparison.provenance import StaleSDKError


def test_each_suite_that_the_command_accepts_has_a_module() -> None:
    assert set(get_args(Suite.__value__)) == set(MODULES)


def test_the_default_suites_send_no_request() -> None:
    assert set(MODULES) - set(OFFLINE_SUITES) == {"descriptions", "advice", "conversation"}


def test_a_suite_with_an_llm_does_not_start_with_a_stale_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(command, "installed_prompts", dict)
    with pytest.raises(StaleSDKError):
        command.run("advice")
