"""Tests for the check of the axioms in the log of `lake build`."""

from pathlib import Path

import pytest
from scripts.ci import lean_axioms

DONE = "Build completed successfully (9402 jobs).\n"


def test_a_theorem_that_depends_on_a_subset_of_the_standard_axioms_passes() -> None:
    log = (
        DONE
        + "info: Axioms.lean:51:0: 'Kernels.CoverPruneMinimal.coverCheck_sufficient' depends on axioms: [propext]\n"
    )

    assert lean_axioms.axiom_problems(log) == []


def test_the_three_standard_axioms_on_wrapped_lines_pass() -> None:
    log = DONE + "info: 'A.b' depends on axioms: [propext,\n Classical.choice,\n Quot.sound]\n"

    assert lean_axioms.axiom_problems(log) == []


def test_a_theorem_with_no_axioms_counts_as_printed_output() -> None:
    assert lean_axioms.axiom_problems(DONE + "info: 'A.b' does not depend on any axioms\n") == []


def test_a_theorem_that_depends_on_sorry_ax_fails_with_its_name() -> None:
    log = DONE + "info: 'A.b' depends on axioms: [propext, sorryAx]\n'A.c' depends on axioms: [propext]\n"

    assert lean_axioms.axiom_problems(log) == ["A.b depends on sorryAx"]


def test_a_new_axiom_fails() -> None:
    log = DONE + "'A.b' depends on axioms: [propext, Classical.choice, Quot.sound, A.myAxiom]\n"

    assert lean_axioms.axiom_problems(log) == ["A.b depends on A.myAxiom"]


@pytest.mark.parametrize(
    ("log", "problem"),
    [
        ("error: build failed\n", "the build did not complete"),
        (DONE + "warning: A.lean:3:8: declaration uses 'sorry'\n", "a declaration uses sorry"),
        (DONE, "Axioms.lean printed no axioms"),
    ],
)
def test_a_broken_build_fails(log: str, problem: str) -> None:
    assert lean_axioms.axiom_problems(log) == [problem]


def test_main_writes_an_error_annotation_and_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "lake-build.log"
    log.write_text(DONE + "'A.b' depends on axioms: [sorryAx]\n", encoding="utf-8")

    assert lean_axioms.main([str(log)]) == 1
    assert capsys.readouterr().err == "::error::A.b depends on sorryAx\n"


def test_main_passes_a_clean_log(tmp_path: Path) -> None:
    log = tmp_path / "lake-build.log"
    log.write_text(DONE + "'A.b' depends on axioms: [propext]\n", encoding="utf-8")

    assert lean_axioms.main([str(log)]) == 0
