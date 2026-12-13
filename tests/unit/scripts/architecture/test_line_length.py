"""Tests for the check of the line length of the Rust and the Lean code."""

from pathlib import Path

import pytest
from scripts.architecture import line_length
from scripts.architecture.line_length import LINE_LENGTH, long_lines


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_a_rust_line_over_the_limit_is_reported_with_its_place(tmp_path: Path) -> None:
    _write(tmp_path, "rust/kernels/src/lib.rs", f"fn short() {{}}\n// {'x' * LINE_LENGTH}\n")
    assert long_lines(tmp_path) == [
        f"rust/kernels/src/lib.rs:2: {LINE_LENGTH + 3} characters, and the limit is {LINE_LENGTH}. Wrap it.",
    ]


def test_a_lean_line_at_the_limit_passes(tmp_path: Path) -> None:
    _write(tmp_path, "proofs/EBaMlProofs/Proof.lean", f"-- {'x' * (LINE_LENGTH - 3)}\n")
    assert long_lines(tmp_path) == []


def test_the_length_counts_characters_not_bytes(tmp_path: Path) -> None:
    # Each ∀ is three bytes in UTF-8, so a count of bytes would report this line.
    _write(tmp_path, "proofs/EBaMlProofs/Proof.lean", "∀" * LINE_LENGTH + "\n")
    assert long_lines(tmp_path) == []


@pytest.mark.parametrize(
    "relative",
    [
        "proofs/vendor/aeneas/Aeneas/Std.lean",
        "proofs/.lake/packages/mathlib/Mathlib.lean",
        "proofs/EBaMlProofs/Kernels/Rust.lean",
        "rust/binding/target/debug/build/out.rs",
    ],
)
def test_vendored_downloaded_and_generated_files_are_skipped(tmp_path: Path, relative: str) -> None:
    _write(tmp_path, relative, "x" * (LINE_LENGTH + 1) + "\n")
    assert long_lines(tmp_path) == []


@pytest.mark.parametrize("relative", ["rust/kernels/tests/kernels.rs", "rust/binding/build.rs"])
def test_a_rust_file_outside_src_is_checked(tmp_path: Path, relative: str) -> None:
    _write(tmp_path, relative, "x" * (LINE_LENGTH + 1) + "\n")
    assert long_lines(tmp_path) == [
        f"{relative}:1: {LINE_LENGTH + 1} characters, and the limit is {LINE_LENGTH}. Wrap it.",
    ]


def test_main_reports_each_long_line_and_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(tmp_path, "rust/guards/src/lib.rs", "x" * (LINE_LENGTH + 1) + "\n")
    monkeypatch.setattr(line_length, "ROOT", tmp_path)
    assert line_length.main() == 1
    assert "rust/guards/src/lib.rs:1:" in capsys.readouterr().err


def test_main_passes_when_every_line_fits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(line_length, "ROOT", tmp_path)
    assert line_length.main() == 0
