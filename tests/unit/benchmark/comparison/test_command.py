"""Tests of the command of the comparison."""

from typing import get_args

from benchmark.comparison.command import MODULES, OFFLINE_SUITES, Suite


def test_each_suite_that_the_command_accepts_has_a_module() -> None:
    assert set(get_args(Suite.__value__)) == set(MODULES)


def test_the_default_suites_send_no_request() -> None:
    assert set(MODULES) - set(OFFLINE_SUITES) == {"descriptions", "advice", "conversation"}
