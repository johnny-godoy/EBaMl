"""Tests for the check that each typed number of a report has a source."""

from pathlib import Path

import pytest
from scripts.evidence import numbers

REPORT = "At most 5000 rows, and 95 % of\nthem. The paper has 41 people."
SOURCES = """
- {text: At most 5000 rows, source: "code.py::ROWS"}
- {text: 95 % of them, source: "code.py::confidence"}
- {text: The paper has 41 people, source: "@paper", place: Section 6}
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "code.py").write_text("ROWS = 5_000\nclass Options:\n    confidence: float = 0.95\n", encoding="utf-8")
    (tmp_path / "references.yml").write_text("paper: {title: A paper}\n", encoding="utf-8")
    (tmp_path / "numbers.yml").write_text(SOURCES, encoding="utf-8")
    (tmp_path / "report.typ").write_text(REPORT, encoding="utf-8")
    return tmp_path


def replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_a_report_with_a_source_for_each_number_passes(root: Path) -> None:
    assert numbers.check(root, root) == []


def test_a_typed_result_with_no_source_fails(root: Path) -> None:
    replace(root / "report.typ", "At most", "It solves 29 of 36 people. At most")
    assert [problem.split(" is typed")[0] for problem in numbers.check(root, root)] == [
        "report.typ:1: the number 29",
        "report.typ:1: the number 36",
    ]


@pytest.mark.parametrize(
    ("file", "old", "new", "message"),
    [
        ("code.py", "5_000", "8_000", "code.py::ROWS does not hold 5000"),
        ("code.py", "0.95", "0.9", "code.py::confidence does not hold 95"),
        ("numbers.yml", "code.py::ROWS", "gone.py::ROWS", "there is no file gone.py"),
        ("numbers.yml", "@paper", "@unknown", "a paper needs a key"),
        ("numbers.yml", ", place: Section 6", "", "a paper needs a key"),
        ("numbers.yml", 'source: "code.py::ROWS"}', "source: references.yml}", "references.yml does not hold 5000"),
        ("report.typ", "At most 5000 rows, and", "And", "no report has this phrase"),
    ],
)
def test_a_wrong_source_fails(root: Path, file: str, old: str, new: str, message: str) -> None:
    replace(root / file, old, new)
    (problem,) = numbers.check(root, root)
    assert message in problem


def test_a_phrase_needs_words_so_that_it_covers_one_claim_only(root: Path) -> None:
    replace(root / "numbers.yml", "text: At most 5000 rows", "text: '5000'")
    assert any("give a phrase" in problem for problem in numbers.check(root, root))


def test_a_file_holds_a_number_only_as_a_whole(root: Path) -> None:
    replace(root / "numbers.yml", "code.py::ROWS", "code.py")
    assert numbers.check(root, root) == []
    replace(root / "code.py", "5_000", "15_000")
    assert numbers.check(root, root) == ["numbers.yml: 'At most 5000 rows': code.py does not hold 5000"]


def test_the_command_fails_on_a_problem(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(numbers, "ROOT", root)
    monkeypatch.setattr(numbers, "REPORTS", Path())
    assert numbers.main() == 0
    replace(root / "report.typ", "At most", "7. At most")
    assert numbers.main() == 1
