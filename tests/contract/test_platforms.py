"""The operating systems that the package claims are the systems that CI and the release workflow test.

The ``Operating System ::`` classifiers of ``pyproject.toml`` tell a user where the package works. The matrices of the
workflows decide where it is tested. Each test reads both sides from their files, as ``test_python_versions.py`` does.
"""

import itertools
import re
from collections.abc import Mapping
from typing import Any

import pytest

from tests.contract.test_python_versions import (
    PYPROJECT,
    ROOT,
    claimed_versions,
    matrix_versions,
    setup_python,
    workflow,
)

# the classifier of the system that each runner image has
CLASSIFIER_OF_RUNNER = {
    "ubuntu": "Operating System :: POSIX :: Linux",
    "macos": "Operating System :: MacOS",
    "windows": "Operating System :: Microsoft :: Windows",
}
# The one pair of a claimed system and a claimed version that no job tests, because a dependency has no wheel for it.
# docs/setup.md names it for the user.
UNSUPPORTED = {("ubuntu-24.04-arm", "3.15")}
X86_64_LINUX = "ubuntu-latest"
ARM64_MACOS = "macos-latest"


def claimed_systems() -> set[str]:
    return {name for name in PYPROJECT["project"]["classifiers"] if name.startswith("Operating System ::")}


def wheel_runners() -> set[str]:
    """List the runners of the systems and processors that get a wheel, with the arm64 runner for the cross build.

    Returns
    -------
    set[str]
        The runner images.

    """
    entries = workflow("wheels.yml")["jobs"]["wheel"]["strategy"]["matrix"]["include"]
    return {ARM64_MACOS if entry["arch"] == "arm64" else entry["os"] for entry in entries}


def pairs_of(job: Mapping[str, Any]) -> set[tuple[str, str]]:
    matrix = job["strategy"]["matrix"]
    excluded = {(entry["os"], entry["python"]) for entry in matrix.get("exclude", [])}
    return set(itertools.product(matrix["os"], matrix["python"])) - excluded


def expected_pairs(runners: set[str]) -> set[tuple[str, str]]:
    return set(itertools.product(runners, claimed_versions())) - UNSUPPORTED


def test_the_package_claims_the_systems_that_get_a_wheel() -> None:
    assert claimed_systems() == {CLASSIFIER_OF_RUNNER[runner.partition("-")[0]] for runner in wheel_runners()}


@pytest.mark.parametrize("job", ["smoke", "verify"])
def test_the_release_installs_on_every_claimed_system_and_version_but_arm64_macos(job: str) -> None:
    # GitHub often has no arm64 macOS runner, so no release job waits for one (test_packaging.py)
    assert pairs_of(workflow("release.yml")["jobs"][job]) == expected_pairs(wheel_runners() - {ARM64_MACOS})


def test_each_system_of_the_release_installs_the_wheel_of_its_platform() -> None:
    matrix = workflow("release.yml")["jobs"]["smoke"]["strategy"]["matrix"]
    wheels = {entry["os"]: entry["wheel"] for entry in matrix["include"]}
    assert set(wheels) == set(matrix["os"])
    assert len(set(wheels.values())) == len(wheels)


def test_the_weekly_test_covers_every_claimed_system_and_version_but_arm64_macos() -> None:
    jobs = workflow("python-versions-weekly.yml")["jobs"]
    linux = set(itertools.product([X86_64_LINUX], matrix_versions(jobs["pytest"])))
    assert jobs["pytest"]["runs-on"] == X86_64_LINUX
    assert pairs_of(jobs["platforms"]) | linux == expected_pairs(wheel_runners() - {ARM64_MACOS})
    assert {"pytest", "platforms"} <= set(jobs["report"]["needs"])


def test_the_daily_test_covers_arm64_macos_on_every_claimed_version() -> None:
    job = workflow("macos-arm64-daily.yml")["jobs"]["test"]
    assert job["runs-on"] == ARM64_MACOS
    assert matrix_versions(job) == claimed_versions()


def test_a_pull_request_tests_one_system_only() -> None:
    jobs = workflow("ci.yml")["jobs"]
    assert {jobs[name]["runs-on"] for name in ("pytest", "pytest-versions")} == {X86_64_LINUX}
    assert setup_python(jobs["pytest"]) in claimed_versions()


def test_the_setup_page_names_the_pair_that_does_not_install() -> None:
    ((_, version),) = UNSUPPORTED
    page = " ".join((ROOT / "docs" / "setup.md").read_text(encoding="utf-8").split())
    assert re.search(rf"Python {re.escape(version)} on Linux arm64", page)
