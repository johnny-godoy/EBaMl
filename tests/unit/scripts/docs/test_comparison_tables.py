"""Tests of the tables that the page "Why not another tool?" shows."""

import itertools
import re
import shutil
from collections.abc import Callable
from pathlib import Path

import msgspec
import pytest
from benchmark.comparison.estimates import Estimate
from benchmark.comparison.jobs import PENDING_FILE, RESULTS_DIR, Pending
from scripts.docs import comparison_tables
from scripts.docs.comparison_tables import TABLES, write_tables

PAGE = comparison_tables.ROOT / "docs" / "why-not.md"


@pytest.fixture
def results(tmp_path: Path) -> Path:
    """Copy the committed results, so that a test can change them.

    Returns
    -------
    Path
        The directory of the copy.

    """
    return Path(shutil.copytree(RESULTS_DIR, tmp_path / "results"))


def set_pending(results: Path, **entries: Pending) -> None:
    (results / PENDING_FILE).write_bytes(msgspec.json.encode(entries))


def cells(table: str, label: str) -> list[str]:
    """Read the row of a table that starts with a label.

    Returns
    -------
    list[str]
        The cells after the label.

    """
    (row,) = [line for line in table.splitlines() if line.startswith(f"| {label} |")]
    return [cell.strip() for cell in row.strip("|").split("|")][1:]


def test_the_page_includes_each_table() -> None:
    included: list[str] = re.findall(
        r'--8<-- "docs/generated/(comparison-[\w-]+\.txt)"',
        PAGE.read_text(encoding="utf-8"),
    )
    assert sorted(included) == sorted(TABLES)


def test_each_table_is_written_from_the_committed_results(tmp_path: Path) -> None:
    paths = write_tables(tmp_path / "generated")
    assert [path.name for path in paths] == list(TABLES)
    assert all(path.read_text(encoding="utf-8").strip() for path in paths)


def test_no_table_becomes_a_page_of_the_site() -> None:
    """The tables were Markdown files, so the site had a page for each one that no nav entry led to."""
    assert not [name for name in TABLES if name.endswith(".md")]


def test_every_row_of_a_table_has_the_cells_of_its_header(tmp_path: Path) -> None:
    for path in write_tables(tmp_path):
        rows = [line.count("|") for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("|")]
        assert len(set(rows)) <= 1, path.name


def test_a_tool_without_a_multiclass_model_shows_none_and_no_zero(results: Path) -> None:
    ebaml, gam_coach, _dice = cells(comparison_tables.recourse_table(results), "Valid plans, a multiclass model")
    assert (ebaml, gam_coach) == ("50 of 50", "none")


def test_the_advice_counts_the_people_of_every_dataset(results: Path) -> None:
    sure = Estimate(1.0, 1.0, 1.0, 4)
    half = Estimate(0.5, 0.0, 1.0, 4)
    rows = [
        {"method": method, "people": 4, "flips": flips}
        for method, flips in itertools.product(("ebaml", "ebaml-facts", "llm-alone"), (sure, half, None))
    ]
    (results / "advice.json").write_bytes(msgspec.json.encode({"summaries": rows}))
    assert cells(comparison_tables.advice_table(results), "Facts of EBaMl, with no LLM") == ["6 of 12"]


@pytest.mark.parametrize(
    ("suite", "table"),
    [
        ("advice", comparison_tables.advice_table),
        ("conversation", comparison_tables.conversation_table),
        ("descriptions", comparison_tables.descriptions_table),
        ("advice", comparison_tables.pending_list),
    ],
)
def test_a_table_says_that_its_suite_is_work_in_progress(
    suite: str,
    table: Callable[[Path], str],
    results: Path,
) -> None:
    set_pending(
        results,
        **{suite: Pending(title="A result", measured=suite != "descriptions", reason="The prompt changed.")},
    )
    assert "The prompt changed." in table(results)


def test_a_suite_with_a_new_result_shows_no_note(results: Path) -> None:
    set_pending(results)
    assert "Work in progress" not in comparison_tables.advice_table(results)
    assert comparison_tables.pending_list(results) == "Each table of this page has a result.\n"


def test_the_descriptions_show_their_scores_after_the_suite_ran(results: Path) -> None:
    score = Estimate(0.75, 0.5, 1.0, 24)
    sources = ("ebaml", "talktoebm", "graph text", "nothing")
    summaries = [{"source": source, "correct": score, "wrong": Estimate(0.1, 0.0, 0.2, 24)} for source in sources]
    (results / "descriptions.json").write_bytes(msgspec.json.encode({"summaries": summaries}))
    set_pending(results)
    assert cells(comparison_tables.descriptions_table(results), "Description of EBaMl") == ["75 %", "10 %"]
