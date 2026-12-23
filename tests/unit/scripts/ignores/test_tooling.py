"""Tests for the reasons of the workarounds of the other tools."""

import pytest
from scripts.ignores import tooling


@pytest.mark.parametrize(
    ("name", "line", "program", "rule"),
    [
        (".github/workflows/ci.yml", "on: # zizmor: ignore[dangerous-triggers]", "zizmor", "dangerous-triggers"),
        ("src/a.py", "value = 1  # nosemgrep: ebaml-no-range-len", "semgrep", "ebaml-no-range-len"),
        ("src/a.py", "value = 1  # nosemgrep", "semgrep", "semgrep ignore"),
        ("a.yml", "key: value # trufflehog:ignore", "trufflehog", "trufflehog ignore"),
        ("a.sh", "# shellcheck disable=SC2054", "shellcheck", "SC2054"),
        ("docs/a.md", "<!-- html-validate-disable-next no-raw-characters -->", "html-validate", "no-raw-characters"),
        ("rust/a.rs", "#[verifier::external_body]", "verus", "verus ignore"),
        ("a.py", "# @ Assume(False)", "nagini", "nagini ignore"),
    ],
)
def test_a_marker_without_a_reason_is_a_problem(name: str, line: str, program: str, rule: str) -> None:
    (site,) = tooling.file_sites(name, line)
    assert (site.program, site.what, site.reason_problem) == (program, rule, "has no reason")


def test_a_reason_directly_after_a_marker_is_read() -> None:
    (site,) = tooling.file_sites("a.yml", "on: # zizmor: ignore[github-env] -- the value is a constant folder")
    assert (site.reason, site.reason_problem) == ("the value is a constant folder", None)


def test_the_reason_of_another_tool_on_the_line_does_not_count() -> None:
    # ci_report.py had nosemgrep markers that passed with the reason of the ruff ignore behind them
    line = "x = 1  # nosemgrep: some-rule  # ruff: ignore[line-too-long] -- a semgrep rule id cannot wrap"
    (site,) = tooling.file_sites("a.py", line)
    assert site.reason_problem == "has no reason"


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("a.py", 'message = "add # nosemgrep: a-rule"'),
        ("CONTRIBUTING.md", "Add `# nosemgrep: a-rule` on the line."),
        ("rust/a.rs", "/// The theorems assume (the bounds)."),
        ("a.txt", "# nosemgrep"),
    ],
)
def test_the_name_of_a_marker_in_text_is_no_workaround(name: str, source: str) -> None:
    assert tooling.file_sites(name, source) == []


@pytest.mark.parametrize(
    ("name", "source", "program"),
    [
        (".github/zizmor.yml", "rules:\n  some-rule:\n    disable: true\n", "zizmor"),
        (".semgrepignore", "build/\n", "semgrep"),
        (".trivyignore", "CVE-2026-0001\n", "trivy"),
        ("prek.toml", '{ id = "actionlint", args = ["-shellcheck="] }\n', "prek"),
        ("pyproject.toml", '[[tool.importlinter.contracts]]\nignore_imports = ["a -> b"]\n', "import-linter"),
        ("pyproject.toml", '[tool.deptry]\nextend_exclude = ["a"]\n', "deptry"),
    ],
)
def test_an_ignoring_setting_needs_a_reason_block_above_it(name: str, source: str, program: str) -> None:
    (site,) = tooling.file_sites(name, source)
    assert (site.program, site.reason_problem) == (program, "has no reason")
    explained = f"# reason: the tool cannot read this file at all\n{source}"
    if name == ".github/zizmor.yml":
        explained = "rules:\n  # reason: the tool cannot read this file at all\n  some-rule:\n    disable: true\n"
    if name == "pyproject.toml":
        first, rest = source.split("\n", 1)
        explained = f"{first}\n# reason: the tool cannot read this file at all\n{rest}"
    (site,) = tooling.file_sites(name, explained)
    assert site.reason_problem is None


def test_every_workaround_of_the_repository_has_a_reason_and_stays_under_the_limit() -> None:
    assert tooling.main() == 0
