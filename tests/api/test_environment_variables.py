"""The ``EBAML_*`` environment variables that a library user sets.

Each test starts a new Python process, because a variable such as ``EBAML_RUNTIME_TYPE_CHECKS`` acts when ``ebaml``
loads, and a variable of the test process cannot change that.
"""

import os
import sys
import textwrap
from collections.abc import Mapping

import pytest
from scripts.fixed_command import CommandResult, run_fixed

# The one hint that the probe breaks: `indent` of `to_json` is a bool.
HINT_PROBE: str = textwrap.dedent(
    """
    import warnings
    import ebaml
    from ebaml.core.json_codec import to_json

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            to_json({}, indent="yes")
        except Exception as error:
            print("error", type(error).__name__)
        else:
            print("ran", sorted({warning.category.__name__ for warning in seen}))
    """,
)


def run_python(code: str, variables: Mapping[str, str]) -> CommandResult:
    """Run ``code`` in a new process whose environment holds only the given ``EBAML_*`` variables.

    Returns
    -------
    CommandResult
        The exit code and the output of the process.

    """
    environment = {name: value for name, value in os.environ.items() if not name.startswith("EBAML_")}
    return run_fixed([sys.executable, "-c", code], env={**environment, **variables})


@pytest.mark.parametrize(
    ("variables", "expected"),
    [
        ({}, "error BeartypeCallHintParamViolation"),
        ({"EBAML_RUNTIME_TYPE_CHECKS": "on"}, "error BeartypeCallHintParamViolation"),
        ({"EBAML_RUNTIME_TYPE_CHECKS": "warn"}, "ran ['UserWarning']"),
        ({"EBAML_RUNTIME_TYPE_CHECKS": "off"}, "ran []"),
    ],
)
def test_the_runtime_type_checks_variable_chooses_what_a_broken_hint_does(
    variables: Mapping[str, str],
    expected: str,
) -> None:
    result = run_python(HINT_PROBE, variables)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


def test_a_value_that_the_runtime_type_checks_variable_does_not_accept_fails_at_import_and_names_the_variable() -> None:
    result = run_python("import ebaml", {"EBAML_RUNTIME_TYPE_CHECKS": "sometimes"})
    assert result.returncode != 0
    assert "InvalidSettingError" in result.stderr
    assert "EBAML_RUNTIME_TYPE_CHECKS" in result.stderr
