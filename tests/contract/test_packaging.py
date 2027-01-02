"""What the package promises to an installer: the files it ships, its extras and the imports that it avoids."""

import importlib.metadata
import importlib.util
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml
from scripts.fixed_command import run_fixed

import ebaml

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT: dict[str, Any] = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
# The packages of the extra `mcp`.
EXTRA_PACKAGES = ("mcp", "cyclopts", "joblib", "polars", "pydantic")
# A plain `import ebaml` must not load these, because a user without the extra has none. joblib and pydantic are left
# out: scikit-learn and the BAML SDK need them, so they are present and loaded without the extra.
SERVER_ONLY_PACKAGES = ("mcp", "cyclopts", "polars")


def test_the_version_of_the_installed_metadata_is_the_version_of_the_project_file() -> None:
    assert ebaml.__version__ == PYPROJECT["project"]["version"] == importlib.metadata.version("ebaml")


def test_the_package_is_typed() -> None:
    assert (Path(ebaml.__file__).parent / "py.typed").is_file()


def test_the_wheel_ships_the_generated_sdk_and_the_bundled_token_weights() -> None:
    assert PYPROJECT["tool"]["maturin"]["python-source"] == "src"
    assert PYPROJECT["tool"]["maturin"]["python-packages"] == ["baml_sdk"]
    assert (Path(ebaml.__file__).parent / "llm" / "token_weights.json").is_file()


def test_a_wheel_built_from_the_source_tree_includes_every_file_of_the_gitignored_sdk() -> None:
    # maturin skips the files that .gitignore names, and baml_sdk is gitignored. cibuildwheel builds the wheel from
    # the source tree, so the include list of the wheel must match every file of the sdk: the stubs and py.typed too.
    source = ROOT / "src"
    maturin = PYPROJECT["tool"]["maturin"]
    wheel_globs = [entry["path"] for entry in maturin["include"] if entry["format"] == "wheel"]
    included = {path for pattern in wheel_globs for path in source.glob(pattern) if path.is_file()}
    sdk_files = {
        path
        for path in (source / "baml_sdk").rglob("*")
        if path.is_file() and path.name != ".gitignore" and "__pycache__" not in path.parts
    }
    assert sdk_files
    assert sdk_files <= included
    assert {"**/.gitignore", "**/__pycache__/**"} <= set(maturin["exclude"])


@pytest.mark.parametrize(("distribution", "source"), [("wheel", ROOT / "src"), ("sdist", ROOT)])
def test_the_include_list_names_every_file_of_the_agent_skill(distribution: str, source: Path) -> None:
    # maturin skips hidden directories, so a wheel without this entry installs with no skill and no error.
    includes = PYPROJECT["tool"]["maturin"]["include"]
    globs = [entry["path"] for entry in includes if entry["format"] == distribution]
    included = {path for pattern in globs for path in source.glob(pattern) if path.is_file()}
    skill_files = {path for path in (ROOT / "src" / "ebaml" / ".agents").rglob("*") if path.is_file()}
    assert skill_files
    assert skill_files <= included


def test_the_release_build_strips_the_symbols_of_the_compiled_module() -> None:
    # pydistcheck in the build job of release.yml fails on a compiled object with debug symbols. The Linux wheels kept
    # them, so the release stopped after the tag, before the GitHub release and the upload.
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    assert cargo["profile"]["release"]["strip"] in {"symbols", True}


def test_the_release_pushes_the_tag_only_after_the_built_files_pass_their_checks() -> None:
    # The version job pushed the tag before the build job checked the wheels. A failed check then left tags with no
    # GitHub release and no upload (v0.17.1, v0.17.2, v0.18.0).
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    jobs = yaml.safe_load(workflow)["jobs"]
    makes_a_tag = {
        name for name, job in jobs.items() for step in job.get("steps", []) if "git tag" in step.get("run", "")
    }
    assert makes_a_tag == {"tag"}
    assert {"build", "smoke"} <= set(jobs["tag"]["needs"])
    assert "tag" in jobs["github-release"]["needs"]
    assert "tag" in jobs["publish"]["needs"]


def test_the_tag_job_has_the_history_that_proves_a_fast_forward_of_main() -> None:
    # With the default depth of 1, the push to main failed with "fetch first" although main had not moved.
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    (checkout,) = [
        step for step in yaml.safe_load(workflow)["jobs"]["tag"]["steps"] if "checkout" in step.get("uses", "")
    ]
    assert checkout["with"]["fetch-depth"] == 0


def test_the_wheel_build_targets_only_the_architecture_of_each_runner() -> None:
    # The dependencies have no wheels for 32-bit Windows, so a win32 wheel cannot install its test extras.
    assert PYPROJECT["tool"]["cibuildwheel"]["archs"] == ["native"]


def test_the_windows_wheel_test_changes_to_the_drive_of_the_project() -> None:
    # On the Windows runner, cmd runs the test command from a folder on drive C:, and the project is on drive D:. A cd
    # without /d keeps the folder on C:, where pytest does not find the tests.
    cibuildwheel = PYPROJECT["tool"]["cibuildwheel"]
    windows_command = cibuildwheel["windows"]["test-command"]
    assert windows_command.startswith("cd /d {project} && ")
    package_tests = (
        cibuildwheel["test-command"]
        .replace("cd {project}", "cd /d {project}")
        .replace(
            "tests/unit ",
            "tests/unit/ebaml ",
        )
    )
    assert windows_command == package_tests


def test_the_wheel_ships_the_compiled_kernels_for_the_limited_api_of_the_oldest_python() -> None:
    oldest = PYPROJECT["project"]["requires-python"].removeprefix(">=").replace(".", "")
    binding = tomllib.loads((ROOT / "rust" / "binding" / "Cargo.toml").read_text())
    assert f"abi3-py{oldest}" in binding["dependencies"]["pyo3"]["features"]
    assert PYPROJECT["tool"]["maturin"]["module-name"] == "ebaml.core._kernels"
    spec = importlib.util.find_spec("ebaml.core._kernels")
    assert spec is not None
    assert spec.origin is not None
    # maturin names the module _kernels.abi3.so on Linux and macOS, and _kernels.pyd on Windows
    name = Path(spec.origin).name
    assert ".abi3." in name or name.endswith(".pyd")


def test_the_extra_for_the_server_names_the_packages_that_only_the_server_imports() -> None:
    extra = PYPROJECT["project"]["optional-dependencies"]["mcp"]
    names = {requirement.split(">")[0].split("=")[0].strip() for requirement in extra}
    assert names == set(EXTRA_PACKAGES)


@pytest.mark.parametrize("package", SERVER_ONLY_PACKAGES)
def test_importing_ebaml_and_loading_the_llm_functions_does_not_load_a_package_of_the_extra(package: str) -> None:
    code = f"import sys, ebaml; ebaml.describe_ebm; ebaml.explain_instance; print({package!r} in sys.modules)"
    result = run_fixed([sys.executable, "-c", code], check=True)
    assert result.stdout.split() == ["False"]


def test_every_runtime_dependency_has_a_lower_bound_and_the_bridge_an_exact_pin() -> None:
    for requirement in PYPROJECT["project"]["dependencies"]:
        assert any(sign in requirement for sign in (">=", "==")), f"{requirement} has no lower bound"
    assert any(requirement.startswith("baml-bridge==") for requirement in PYPROJECT["project"]["dependencies"])


def test_linux_on_aarch64_takes_the_ortools_release_that_has_a_wheel_for_it() -> None:
    # OR-Tools 10.0.0rc1 ships no wheel for Linux on aarch64, so the install of the wheel job on that runner failed.
    ortools = [req for req in PYPROJECT["project"]["dependencies"] if req.startswith("ortools")]
    on_aarch64 = [req for req in ortools if "platform_machine == 'aarch64'" in req]
    elsewhere = [req for req in ortools if "platform_machine != 'aarch64'" in req]
    assert len(on_aarch64) == 1
    assert "<10" in on_aarch64[0]
    assert len(elsewhere) == 1
    assert "<10" not in elsewhere[0]


def test_the_scripts_of_the_project_are_the_commands_that_the_docs_name() -> None:
    documented = (ROOT / "README.md").read_text(encoding="utf-8") + (ROOT / "docs" / "index.md").read_text(
        encoding="utf-8",
    )
    for name in PYPROJECT["project"]["scripts"]:
        assert name in documented or name in "".join(
            path.read_text(encoding="utf-8") for path in (ROOT / "docs").glob("*.md")
        )


def test_the_release_writes_the_attestations_that_uv_publish_uploads_and_then_checks_them() -> None:
    # uv publish creates no attestation, so without the attest step PyPI got files with no provenance.
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    jobs = yaml.safe_load(workflow)["jobs"]
    steps = [step.get("uses", "") + step.get("run", "") for step in jobs["publish"]["steps"]]
    (attest,) = [position for position, step in enumerate(steps) if step.startswith("astral-sh/attest-action@")]
    (upload,) = [position for position, step in enumerate(steps) if step.startswith("uv publish")]
    assert attest < upload
    assert any("/provenance" in step.get("run", "") for step in jobs["verify"]["steps"])


def test_the_release_starts_only_after_the_ci_run_of_a_push_or_by_hand() -> None:
    # The branch filter of workflow_run reads the branch name of the CI run, which a fork chooses.
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    condition = yaml.safe_load(workflow)["jobs"]["version"]["if"]
    assert "github.event.workflow_run.event == 'push'" in condition


def test_no_release_job_waits_for_an_arm64_macos_runner() -> None:
    # GitHub often has no arm64 macOS runner: the job was cancelled, and no platform got its release.
    intel_or_other = re.compile(r"^(ubuntu-|windows-|macos-\d+-intel$)")
    workflows = ROOT / ".github" / "workflows"
    wheel = yaml.safe_load((workflows / "wheels.yml").read_text(encoding="utf-8"))["jobs"]["wheel"]
    labels = [entry["os"] for entry in wheel["strategy"]["matrix"]["include"]]
    for name in ("release.yml", "wheels.yml"):
        jobs = yaml.safe_load((workflows / name).read_text(encoding="utf-8"))["jobs"]
        labels += [job["runs-on"] for job in jobs.values() if not job.get("runs-on", "${{").startswith("${{")]
        labels += [label for job in jobs.values() for label in job.get("strategy", {}).get("matrix", {}).get("os", [])]
    assert [label for label in labels if not intel_or_other.match(label)] == []


def test_the_cross_built_arm64_wheel_is_checked_and_then_tested_on_an_arm64_runner() -> None:
    workflows = ROOT / ".github" / "workflows"
    wheel = yaml.safe_load((workflows / "wheels.yml").read_text(encoding="utf-8"))["jobs"]["wheel"]
    assert "arm64" in [entry["arch"] for entry in wheel["strategy"]["matrix"]["include"]]
    assert any("lipo -archs" in step.get("run", "") for step in wheel["steps"])
    daily = yaml.safe_load((workflows / "macos-arm64-daily.yml").read_text(encoding="utf-8"))
    assert daily["jobs"]["test"]["runs-on"] == "macos-latest"
    assert any("--only-binary ebaml" in step.get("run", "") for step in daily["jobs"]["test"]["steps"])
