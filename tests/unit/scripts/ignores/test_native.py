"""Tests for the check that each workaround of the Rust and the Lean code carries a written reason."""

from pathlib import Path

import pytest
from scripts.ignores import native
from scripts.ignores.native import config_sites, find_native_sites, lean_sites, rust_sites

REASON = "a reason of more than four words"


def _summary(sites: list[native.Site]) -> list[tuple[int, str, str, str]]:
    return [(site.line, site.program, site.what, site.reason) for site in sites]


def test_each_lint_of_an_expect_attribute_is_a_site_with_its_reason() -> None:
    source = f'//! Docs.\n#![expect(\n    clippy::indexing_slicing,\n    unused,\n    reason = "{REASON}"\n)]\n'
    assert _summary(rust_sites("lib.rs", source)) == [
        (2, "clippy", "clippy::indexing_slicing", REASON),
        (2, "rustc", "unused", REASON),
    ]


def test_an_expect_with_no_reason_has_an_empty_reason() -> None:
    [site] = rust_sites("lib.rs", "#[expect(clippy::float_cmp)]\nfn case() {}\n")
    assert site.reason_problem == "has no reason"


def test_a_skip_of_rustfmt_takes_the_reason_of_its_comment() -> None:
    source = f"#[rustfmt::skip] // {REASON}\nfn table() {{}}\n#[rustfmt::skip]\nfn other() {{}}\n"
    assert _summary(rust_sites("lib.rs", source)) == [
        (1, "rustfmt", "rustfmt::skip", REASON),
        (3, "rustfmt", "rustfmt::skip", ""),
    ]


def test_a_lean_workaround_takes_the_reason_of_its_line_or_of_the_block_above() -> None:
    source = (
        f"set_option linter.flexible false in -- {REASON}\n"
        "theorem first : True := trivial\n"
        f"-- reason: {REASON}\n"
        "set_option maxHeartbeats 400000 in\n"
        "theorem second : True := trivial\n"
        "@[nolint unusedArguments]\n"
        "def third (count : Nat) : Nat := 0\n"
    )
    assert _summary(lean_sites("Proof.lean", source)) == [
        (1, "lean", "set_option linter.flexible false", REASON),
        (4, "lean", "set_option maxHeartbeats 400000", REASON),
        (6, "lean", "@[nolint unusedArguments]", ""),
    ]


def test_a_lean_option_that_turns_a_linter_on_is_no_workaround() -> None:
    assert lean_sites("Proof.lean", "set_option linter.flexible true\n") == []


def test_a_lint_at_level_allow_in_cargo_needs_a_reason() -> None:
    source = (
        "[workspace.lints.clippy]\n"
        'pedantic = { level = "warn", priority = -1 }\n'
        f"# reason: {REASON}\n"
        'missing_const_for_fn = "allow"\n'
        'module_name_repetitions = { level = "allow" }\n'
    )
    assert _summary(config_sites("Cargo.toml", source)) == [
        (4, "clippy", "workspace.lints.clippy.missing_const_for_fn", REASON),
        (5, "clippy", "workspace.lints.clippy.module_name_repetitions", REASON),
    ]


def test_a_blank_line_ends_the_group_that_a_reason_covers() -> None:
    source = f"# reason: {REASON}\nallow-unwrap-in-tests = true\n\nallow-panic-in-tests = true\nmax-width = 3\n"
    assert _summary(config_sites("clippy.toml", source)) == [
        (2, "clippy", "allow-unwrap-in-tests", REASON),
        (4, "clippy", "allow-panic-in-tests", ""),
    ]


@pytest.mark.parametrize("setting", ["allowed-idents-below-min-chars = []", "allow-unwrap-in-tests = false"])
def test_a_clippy_allowance_that_allows_nothing_is_no_workaround(setting: str) -> None:
    assert config_sites("clippy.toml", f"{setting}\n") == []


def test_an_ignore_of_rustfmt_is_a_site() -> None:
    assert _summary(config_sites("rustfmt.toml", 'ignore = ["generated.rs"]\n')) == [(1, "rustfmt", "ignore", "")]


def test_each_lake_library_reports_its_own_line() -> None:
    source = (
        "[[lean_lib]]\n"
        'name = "First"\n'
        "leanOptions = {weak.linter.flexible = true}\n"
        "\n"
        "[[lean_lib]]\n"
        'name = "Second"\n'
        f"# reason: {REASON}\n"
        "allowNonModules = true\n"
        "leanOptions = {weak.linter.style.header = false}\n"
    )
    assert _summary(config_sites("proofs/lakefile.toml", source)) == [
        (8, "lean", "allowNonModules", REASON),
        (9, "lean", "weak.linter.style.header", REASON),
    ]


def test_a_config_that_does_not_parse_has_no_site() -> None:
    assert config_sites("Cargo.toml", "[lints\n") == []


def test_the_scan_skips_generated_vendored_and_built_files(tmp_path: Path) -> None:
    files = {
        "rust/kernels/src/lib.rs": "#[expect(clippy::float_cmp)]\nfn case() {}\n",
        "target/debug/build/out.rs": "#[expect(clippy::float_cmp)]\nfn case() {}\n",
        "proofs/vendor/aeneas/Std.lean": "set_option linter.flexible false\n",
        "proofs/EBaMlProofs/Kernels/Rust.lean": "set_option linter.unusedVariables false\n",
        "proofs/EBaMlProofs/Model.lean": "@[nolint docBlame]\ndef kernel : Nat := 1\n",
    }
    for relative, text in files.items():
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text(text)
    assert [site.file for site in find_native_sites(tmp_path)] == [
        "proofs/EBaMlProofs/Model.lean",
        "rust/kernels/src/lib.rs",
    ]


def test_the_check_fails_on_a_thin_reason_and_on_a_repeat(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    thin = native.Site("clippy", "lib.rs", 1, "clippy::float_cmp", "exact")
    repeated = [native.Site("lean", "Proof.lean", line, "@[nolint docBlame]", REASON) for line in range(1, 8)]
    monkeypatch.setattr(native, "find_native_sites", lambda: [thin, *repeated])
    assert native.main() == 1
    errors = capsys.readouterr().err
    assert "lib.rs:1 (clippy): reason is too thin" in errors
    assert "7 sites ignore `@[nolint docBlame]`" in errors


def test_the_check_passes_when_every_reason_is_written(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native, "find_native_sites", lambda: [native.Site("lean", "Proof.lean", 1, "x", REASON)])
    assert native.main() == 0
