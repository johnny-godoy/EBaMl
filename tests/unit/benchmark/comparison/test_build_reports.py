"""Tests of the reports: each one compiles with the committed results."""

from pathlib import Path

import pytest
from benchmark.comparison.build_reports import main, report_names


@pytest.mark.parametrize("name", report_names())
def test_the_report_compiles_with_the_committed_results(name: str, tmp_path: Path) -> None:
    assert main([name, "--output", str(tmp_path)]) == 0
    assert (tmp_path / f"{name}.pdf").read_bytes().startswith(b"%PDF")
