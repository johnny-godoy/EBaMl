"""Tests of the script that checks the pins of Verus and runs Verus on ``rust/guards``."""

import os
from collections.abc import Sequence
from pathlib import Path

import pytest
from scripts.fixed_command import CommandResult
from scripts.verification import verus

MANIFEST = f'[package]\nname = "ebaml-guards"\n\n[dependencies]\nvstd = "={verus.VSTD_VERSION}"\n'
LOCKFILE = (
    f'[[package]]\nname = "attrs"\nversion = "1"\n\n[[package]]\nname = "vstd"\nversion = "{verus.VSTD_VERSION}"\n'
)
TOOLCHAIN_FILE = f'[toolchain]\nchannel = "{verus.RUST_TOOLCHAIN}"\ncomponents = ["clippy"]\n'


def test_the_exact_requirement_of_vstd_is_read() -> None:
    assert verus.required_vstd_version(MANIFEST) == verus.VSTD_VERSION


def test_a_table_requirement_of_vstd_is_read() -> None:
    manifest = '[dependencies]\nvstd = { version = "=1.2.3", default-features = false }\n'
    assert verus.required_vstd_version(manifest) == "1.2.3"


@pytest.mark.parametrize(
    "manifest",
    ['[dependencies]\nvstd = "1.2.3"\n', '[dependencies]\nvstd = { path = "../vstd" }\n', "[package]\n"],
)
def test_a_requirement_that_is_not_exact_has_no_version(manifest: str) -> None:
    assert verus.required_vstd_version(manifest) is None


def test_the_locked_versions_of_vstd_are_read_in_order() -> None:
    lockfile = LOCKFILE + '\n[[package]]\nname = "vstd"\nversion = "2"\n'
    assert verus.locked_vstd_versions(lockfile) == [verus.VSTD_VERSION, "2"]


@pytest.mark.parametrize("toolchain_file", ["[toolchain]\nchannel = 1\n", '[toolchain]\nprofile = "minimal"\n', ""])
def test_a_toolchain_file_with_no_channel_has_no_toolchain(toolchain_file: str) -> None:
    assert verus.pinned_toolchain(toolchain_file) is None


def test_equal_pins_give_no_problem() -> None:
    assert verus.pin_problems(manifest=MANIFEST, lockfile=LOCKFILE, toolchain_file=TOOLCHAIN_FILE) == []


def test_a_toolchain_file_with_another_rust_than_the_release_is_a_problem() -> None:
    toolchain_file = TOOLCHAIN_FILE.replace(verus.RUST_TOOLCHAIN, "stable")
    [problem] = verus.pin_problems(manifest=MANIFEST, lockfile=LOCKFILE, toolchain_file=toolchain_file)
    assert problem == (
        f"rust-toolchain.toml pins Rust stable, and Verus {verus.VERUS_RELEASE} needs Rust {verus.RUST_TOOLCHAIN}"
    )


def test_a_requirement_of_another_vstd_than_the_release_is_a_problem() -> None:
    [problem] = verus.pin_problems(
        manifest=MANIFEST.replace(verus.VSTD_VERSION, "9"),
        lockfile=LOCKFILE,
        toolchain_file=TOOLCHAIN_FILE,
    )
    assert problem == (
        f"rust/guards/Cargo.toml requires vstd 9, and Verus {verus.VERUS_RELEASE} has {verus.VSTD_VERSION}"
    )


def test_a_lockfile_with_a_second_vstd_is_a_problem() -> None:
    lockfile = LOCKFILE + '\n[[package]]\nname = "vstd"\nversion = "2"\n'
    [problem] = verus.pin_problems(manifest=MANIFEST, lockfile=lockfile, toolchain_file=TOOLCHAIN_FILE)
    assert problem.startswith(f"Cargo.lock holds vstd ['{verus.VSTD_VERSION}', '2']")


def test_the_pins_of_the_repository_agree() -> None:
    assert verus.main(["--pins-only"]) == 0


def test_the_pins_are_printed_for_the_workflow(capsys: pytest.CaptureFixture[str]) -> None:
    assert verus.main(["--print-pins"]) == 0
    assert capsys.readouterr().out == f"VERUS_RELEASE={verus.VERUS_RELEASE}\nRUST_TOOLCHAIN={verus.RUST_TOOLCHAIN}\n"


def test_a_pin_problem_fails_before_any_proof(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest = tmp_path / "Cargo.toml"
    manifest.write_text(MANIFEST.replace(verus.VSTD_VERSION, "9"), encoding="utf-8")
    monkeypatch.setattr(verus, "GUARDS_MANIFEST", manifest)
    monkeypatch.setattr(verus, "run_fixed", None)
    assert verus.main([]) == 1
    assert "requires vstd 9" in capsys.readouterr().err


def test_a_missing_cargo_verus_fails_with_the_release_to_install(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def which(name: str) -> str | None:
        return "/bin/cargo" if name == "cargo" else None

    monkeypatch.setattr(verus.shutil, "which", which)
    assert verus.main([]) == 1
    assert capsys.readouterr().err == f"put cargo and the cargo-verus of Verus {verus.VERUS_RELEASE} on the path\n"


@pytest.mark.parametrize(("returncode", "expected"), [(0, 0), (1, 1)])
def test_the_command_runs_verus_on_the_guards_and_passes_on_its_result(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    returncode: int,
    expected: int,
) -> None:
    calls: list[list[str]] = []

    def run(argv: Sequence[str | os.PathLike[str]], *, cwd: str | os.PathLike[str] | None = None) -> CommandResult:
        assert cwd == verus.ROOT
        calls.append([os.fspath(word) for word in argv])
        return CommandResult(returncode=returncode, stdout="verification results:: 15 verified\n", stderr="")

    def which(name: str) -> str:
        return f"/bin/{name}"

    monkeypatch.setattr(verus.shutil, "which", which)
    monkeypatch.setattr(verus, "run_fixed", run)
    assert verus.main([]) == expected
    target = str(verus.ROOT / "target" / "verus")
    assert calls == [["/bin/cargo", "verus", "verify", "-p", "ebaml-guards", "--target-dir", target]]
    assert capsys.readouterr().out == "verification results:: 15 verified\n"
