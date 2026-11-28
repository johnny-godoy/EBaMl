"""The Python versions that the package claims are the versions that CI tests.

``requires-python`` and the classifiers of ``pyproject.toml`` tell an installer which versions work. The matrices of
the workflows decide which versions are tested. A claim that differs from the matrix promises a version that no run
tested, or hides a version that works, so each test reads both sides from their files.
"""

import re
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
PYPROJECT: dict[str, Any] = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
CLASSIFIER = re.compile(r"^Programming Language :: Python :: (3\.\d+)$")


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def claimed_versions() -> list[str]:
    found = [
        match.group(1) for classifier in PYPROJECT["project"]["classifiers"] if (match := CLASSIFIER.match(classifier))
    ]
    return sorted(found, key=version_key)


def workflow(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    return loaded


def matrix_versions(job: Mapping[str, Any]) -> list[str]:
    return sorted(job["strategy"]["matrix"]["python"], key=version_key)


def setup_python(job: Mapping[str, Any]) -> str:
    (step,) = [step for step in job["steps"] if step.get("uses") == "./.github/actions/setup"]
    version: str = step["with"]["python"]
    return version


def test_requires_python_starts_at_the_oldest_claimed_version() -> None:
    assert PYPROJECT["project"]["requires-python"] == f">={claimed_versions()[0]}"


def test_the_claimed_versions_have_no_gap() -> None:
    minors = [version_key(version)[1] for version in claimed_versions()]
    assert minors == list(range(minors[0], minors[-1] + 1))


def test_the_tests_run_on_a_version_that_the_package_accepts() -> None:
    assert sys.version_info[:2] >= version_key(claimed_versions()[0])


def test_the_development_version_is_a_claimed_version() -> None:
    assert (ROOT / ".python-version").read_text(encoding="utf-8").strip() in claimed_versions()


def test_ci_on_main_tests_every_claimed_version() -> None:
    jobs = workflow("ci.yml")["jobs"]
    tested = [setup_python(jobs["pytest"]), *matrix_versions(jobs["pytest-versions"])]
    assert sorted(tested, key=version_key) == claimed_versions()


def test_ci_of_a_pull_request_tests_the_oldest_and_the_newest_version() -> None:
    jobs = workflow("ci.yml")["jobs"]
    matrix = jobs["pytest-versions"]["strategy"]["matrix"]
    skipped = {entry["python"] for entry in matrix["exclude"] if entry["event"] == "pull_request"}
    pull_request = {setup_python(jobs["pytest"]), *(set(matrix["python"]) - skipped)}
    assert pull_request == {claimed_versions()[0], claimed_versions()[-1]}


def test_the_coverage_gate_runs_on_the_newest_version() -> None:
    assert setup_python(workflow("ci.yml")["jobs"]["pytest"]) == claimed_versions()[-1]


def test_the_release_installs_the_built_files_on_every_claimed_version() -> None:
    jobs = workflow("release.yml")["jobs"]
    assert matrix_versions(jobs["smoke"]) == claimed_versions()
    assert matrix_versions(jobs["verify"]) == claimed_versions()


def test_the_weekly_install_check_covers_every_claimed_version() -> None:
    assert matrix_versions(workflow("install-weekly.yml")["jobs"]["install"]) == claimed_versions()


def test_the_weekly_test_covers_every_claimed_version_and_a_newer_pre_release() -> None:
    jobs = workflow("python-versions-weekly.yml")["jobs"]
    assert matrix_versions(jobs["pytest"]) == claimed_versions()
    (pre_release,) = matrix_versions(jobs["pre-release"])
    major, newest_minor = version_key(claimed_versions()[-1])
    assert version_key(pre_release) == (major, newest_minor + 1)
