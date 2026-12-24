"""Compile the Typst reports of the comparison to PDF.

Usage: ``uv run python -m benchmark.comparison.build_reports [NAME ...]``. A report reads the results of the suites, so
run it after the suites.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

import cyclopts
import typst

ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
# the shared parts, which are no report of their own
SHARED = "report"

app: cyclopts.App = cyclopts.App(name="build_reports", help=__doc__.splitlines()[0], result_action="return_value")


def report_names() -> list[str]:
    """List the reports.

    Returns
    -------
    list[str]
        The name of each report, in alphabetical order.

    """
    return sorted(path.stem for path in REPORTS_DIR.glob("*.typ") if path.stem != SHARED)


@app.default
def build(*names: str, output: Path = REPORTS_DIR) -> int:
    """Compile the reports.

    Parameters
    ----------
    names: str
        The names of the reports, for example ``recourse``. The default compiles every report.
    output: Path
        The directory of the PDF files.

    Returns
    -------
    int
        The exit code, 0.

    """
    output.mkdir(parents=True, exist_ok=True)
    for name in names or report_names():
        typst.compile(REPORTS_DIR / f"{name}.typ", output=output / f"{name}.pdf", root=ROOT)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command.

    Parameters
    ----------
    argv: Sequence[str], optional
        The arguments. The default reads them from the command line.

    Returns
    -------
    int
        The exit code.

    """
    result = app(sys.argv[1:] if argv is None else list(argv))
    return result if isinstance(result, int) else 0


if __name__ == "__main__":
    sys.exit(main())
