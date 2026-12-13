"""Tests of the check of the warnings in the log of `lake build`."""

from pathlib import Path

import pytest
from scripts.ci import lean_warnings

CLEAN_LOG = "⚠ [10/20] Replayed FP.Native.Unpack\nBuild completed successfully (20 jobs).\n"


def test_a_warning_of_a_proof_file_fails() -> None:
    log = "warning: EBaMlProofs/Recourse/Plans.lean:12:4: this tactic is never executed\n"
    assert lean_findings_of(log) == [log.strip()]


def test_a_warning_of_the_kernels_package_fails() -> None:
    log = "warning: ././kernels/EBaMlKernels/Alternatives.lean:3:0: unused variable `count`\n"
    assert lean_findings_of(log) == [log.strip()]


def test_an_error_fails() -> None:
    log = "error: EBaMlProofs/Kernels/ThresholdSearch.lean:66:2: unsolved goals\n"
    assert lean_findings_of(log) == [log.strip()]


@pytest.mark.parametrize(
    "log",
    [
        "warning: vendor/lean-ieee754/FP/Native/Unpack.lean:8:2: unused variable `bits`",
        "warning: ././vendor/aeneas/Aeneas/Std.lean: imports `Mathlib.Tactic` from package `mathlib`",
        "warning: proofs/vendor/aeneas/Aeneas.lean:1:0: unused variable `x`",
        "warning: /home/runner/work/EBaMl/EBaMl/proofs/vendor/aeneas/Aeneas.lean:1:0: unused variable `x`",
        "warning: ././.lake/packages/batteries/Batteries/Data/List.lean:3:0: unused variable `x`",
    ],
)
def test_a_warning_of_a_vendored_or_downloaded_file_passes(log: str) -> None:
    assert lean_findings_of(log) == []


def test_a_clean_log_passes() -> None:
    assert lean_findings_of(CLEAN_LOG) == []


def test_main_writes_an_error_annotation_and_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "lake.log"
    log.write_text("warning: EBaMlProofs/A.lean:1:0: unused variable `x`\n", encoding="utf-8")
    assert lean_warnings.main([str(log)]) == 1
    assert capsys.readouterr().err == "::error::warning: EBaMlProofs/A.lean:1:0: unused variable `x`\n"


def test_main_passes_a_clean_log(tmp_path: Path) -> None:
    log = tmp_path / "lake.log"
    log.write_text(CLEAN_LOG, encoding="utf-8")
    assert lean_warnings.main([str(log)]) == 0


def lean_findings_of(log: str) -> list[str]:
    return lean_warnings.lean_findings(log)
