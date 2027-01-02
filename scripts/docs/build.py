"""Build or serve the documentation with Zensical, after the marimo notebooks and the proof papers are exported.

Run it from the repo root: ``uv run --group docs python -m scripts.docs.build [build|serve]``. CI runs the same
command, so a local build fails exactly when CI fails.

The proof papers of ``proofs/papers/<topic>/paper.typ`` are compiled into ``docs/proofs/<topic>.pdf`` in the same way,
and the proof pages link to them. The reports of the comparison benchmark go to ``docs/reports/<name>.pdf``, and
``scripts/docs/comparison_tables.py`` writes their main numbers as tables into ``docs/generated/``.
``scripts/docs/figures.py`` writes the figures of the pages into ``docs/generated/``
from a fitted EBM. ``overrides/main.html`` shows the version of the package at the top of each page, and the script
writes that version into ``overrides/version.txt``.

The notebook pages embed ``notebooks/<name>.html``. The script exports these files into ``docs/notebooks/`` before
the build. Zensical copies a non-Markdown file of ``docs/`` to the site unchanged, so the public URL stays
``notebooks/<name>.html``. The folder is gitignored, and it survives the rebuilds of ``zensical serve``. The other
choice, an export into ``site/`` after the build, loses the files when a rebuild empties ``site/``. Zensical also
ignores a ``hooks`` setting without a warning, so a hook cannot run the export. A notebook is exported again only
when it, or the package that it runs, is newer than its output. The staleness check keeps repeated local builds fast.

Zensical prints a ``griffe:`` warning for a docstring that does not render, for example a parameter that the function
does not have, and still exits with code 0. The ``build`` command fails when the output has such a warning.

Strict mode checks the Markdown links only. Zensical also rewrites a relative link in raw HTML, such as the ``<iframe>``
of a notebook page, as if it were relative to the Markdown file. A link that is relative to the page URL then gets one
``../`` too many. It works on a local server at ``/``, but it leaves the project path on GitHub Pages and gives a 404.
So the ``build`` command also resolves every relative ``href`` and ``src`` of the built pages under the path of
``site_url``, and fails when a link leaves that path or names a file that the site does not have.
"""

import posixpath
import re
import sys
import tomllib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urljoin, urlsplit

import cyclopts
import structlog
import typst
from benchmark.comparison.build_reports import build as build_reports

from scripts.docs.comparison_tables import write_tables
from scripts.docs.figures import write_figures
from scripts.fixed_command import CommandFailedError, run_fixed

logger: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS: tuple[Path, ...] = (
    ROOT / "notebooks" / "global_explanations.py",
    ROOT / "notebooks" / "local_explanations.py",
    ROOT / "notebooks" / "recourse.py",
    ROOT / "notebooks" / "audiences.py",
    ROOT / "notebooks" / "languages.py",
    ROOT / "notebooks" / "model_providers.py",
    ROOT / "notebooks" / "multiclass.py",
    ROOT / "notebooks" / "model_kinds.py",
    ROOT / "notebooks" / "vision.py",
    ROOT / "notebooks" / "pair_terms.py",
    ROOT / "notebooks" / "model_editing.py",
    ROOT / "notebooks" / "mcp_server.py",
    ROOT / "notebooks" / "baml_agent.py",
    ROOT / "notebooks" / "chat.py",
    ROOT / "notebooks" / "async_explanations.py",
)
EXPORT_DIR = ROOT / "docs" / "notebooks"
# the notebooks run the package, so a change to any module makes the output stale
PACKAGE: tuple[Path, ...] = tuple(sorted((ROOT / "src" / "ebaml").rglob("*.py")))
PAPERS_ROOT = ROOT / "proofs" / "papers"
PAPER_DIR = ROOT / "docs" / "proofs"
REPORT_DIR = ROOT / "docs" / "reports"
WARNING_PREFIX = "griffe:"
CONFIG = ROOT / "zensical.toml"
PYPROJECT = ROOT / "pyproject.toml"
VERSION_FILE = ROOT / "overrides" / "version.txt"
SITE_DIR = ROOT / "site"
# Zensical writes every attribute in double quotes
LINK: re.Pattern[str] = re.compile(r'\b(?:href|src)="([^"]*)"')


def _is_stale(output: Path, notebook: Path) -> bool:
    """Whether the exported notebook is missing, or older than the notebook or the package it runs.

    ``zensical serve`` rebuilds on every edit of the docs, and running the notebook takes a while.

    Parameters
    ----------
    output: Path
        The exported notebook.
    notebook: Path
        The source of the notebook.

    Returns
    -------
    bool
        True if the notebook has to be exported again.

    """
    sources = (notebook, *PACKAGE)
    return not output.exists() or any(source.stat().st_mtime > output.stat().st_mtime for source in sources)


def export_notebooks() -> None:
    """Export the marimo notebooks, with the output of their cells, into ``docs/notebooks/``.

    The LLM cells of the notebooks only run on a button press, so the export needs no API key.

    Raises
    ------
    CommandFailedError
        If marimo fails, for example when a cell raises an error. The incomplete file is deleted first.

    """
    for notebook in NOTEBOOKS:
        output = EXPORT_DIR / f"{notebook.stem}.html"
        if not _is_stale(output, notebook):
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "marimo", "export", "html", str(notebook), "-o", str(output), "--force"]
        try:
            run_fixed(command, cwd=ROOT, capture_output=False, check=True)
        except CommandFailedError:
            # marimo writes the file even when a cell fails, and the next run would take it as fresh
            output.unlink(missing_ok=True)
            raise


def export_papers() -> None:
    """Compile each proof paper of ``proofs/papers/`` into ``docs/proofs/<topic>.pdf``.

    The paper of a topic imports the shared style of ``proofs/papers/``, so that folder is the root of the compilation.
    Compiling takes a second, so the function compiles every paper on every call. A paper that does not compile fails
    the build.

    """
    for paper in sorted(PAPERS_ROOT.glob("*/paper.typ")):
        PAPER_DIR.mkdir(parents=True, exist_ok=True)
        typst.compile(paper, output=PAPER_DIR / f"{paper.parent.name}.pdf", root=PAPERS_ROOT)


def write_version() -> None:
    """Write the version of ``pyproject.toml`` into the file that the template of the pages includes.

    The release workflow raises the version in ``pyproject.toml`` only, and its push to ``main`` builds the site again.

    """
    version: str = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["version"]
    VERSION_FILE.write_text(version, encoding="utf-8")


def write_sources() -> None:
    """Write each file that the pages show and that git does not track."""
    write_version()
    export_notebooks()
    export_papers()
    build_reports(output=REPORT_DIR)
    write_figures()
    write_tables()


def find_warnings(output: str) -> list[str]:
    """Find the docstring warnings in the output of a Zensical build.

    Parameters
    ----------
    output: str
        The text that the build printed.

    Returns
    -------
    list[str]
        The lines that start with ``griffe:``, in order.

    """
    return [line for line in output.splitlines() if line.startswith(WARNING_PREFIX)]


def base_path() -> str:
    """Read the path of ``site_url`` in ``zensical.toml``, where GitHub Pages serves the site.

    Returns
    -------
    str
        The path, for example ``/EBaMl/``.

    """
    config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    site_url: str = config["project"]["site_url"]
    return urlsplit(site_url).path


def _is_broken(site: Path, base: str, page_url: str, link: str) -> bool:
    """Whether a relative link of a page leaves the site, or names a file that the site does not have.

    Parameters
    ----------
    site: Path
        The built site.
    base: str
        The path of the site on the server, with a slash at the end.
    page_url: str
        The path of the page on the server.
    link: str
        The value of the ``href`` or ``src`` attribute.

    Returns
    -------
    bool
        True if the server gives a 404 for the link. An external link, or a link to a part of the same page, is not
        broken.

    """
    parts = urlsplit(link)
    if parts.scheme or parts.netloc or not parts.path:
        return False
    # normpath drops the slash at the end, so ``./..`` on a top page gives the base path without its slash
    path = f"{posixpath.normpath(urljoin(page_url, parts.path))}/"
    if not path.startswith(base):
        return True
    target = site / unquote(path.removeprefix(base))
    return not (target.is_file() or (target / "index.html").is_file())


def find_broken_links(site: Path, base: str) -> list[str]:
    """Find the relative links of the built pages that the server cannot serve.

    Parameters
    ----------
    site: Path
        The built site.
    base: str
        The path of the site on the server, with a slash at the end.

    Returns
    -------
    list[str]
        One ``<page>: <link>`` line for each broken link, in the order of the pages and the links.

    """
    broken: list[str] = []
    for page in sorted(site.rglob("index.html")):
        page_url = base + page.relative_to(site).as_posix()
        broken.extend(
            f"{page.relative_to(site).as_posix()}: {link}"
            for link in LINK.findall(page.read_text(encoding="utf-8"))
            if _is_broken(site, base, page_url, link)
        )
    return broken


def build() -> int:
    """Write the sources of the pages, build the site strictly, and fail on a warning or a broken link.

    Returns
    -------
    int
        The exit code: the code of Zensical if it fails, 1 if the output has a warning or the site has a broken link,
        and 0 otherwise.

    """
    write_sources()
    command = [sys.executable, "-m", "zensical", "build", "--strict"]
    result = run_fixed(command, cwd=ROOT)
    # one text for both streams, so the gate sees the warnings wherever Zensical writes them
    output = result.stdout + result.stderr
    sys.stdout.write(output)
    if result.returncode:
        return result.returncode
    warnings = find_warnings(output)
    for warning in warnings:
        logger.error("docstring warning", warning=warning)
    broken = find_broken_links(SITE_DIR, base_path())
    for link in broken:
        logger.error("broken link", link=link)
    return int(bool(warnings or broken))


def serve() -> int:
    """Write the sources of the pages, and start the preview server of Zensical.

    Returns
    -------
    int
        The exit code of the server.

    """
    write_sources()
    command = [sys.executable, "-m", "zensical", "serve"]
    return run_fixed(command, cwd=ROOT, capture_output=False).returncode


COMMANDS: dict[str, Callable[[], int]] = {"build": build, "serve": serve}

app: cyclopts.App = cyclopts.App(
    name="build_docs",
    help=__doc__.splitlines()[0] if __doc__ else None,
    result_action="return_value",
)


@app.default
def run_command(command: Literal["build", "serve"] = "build") -> int:
    """Run one command of the script.

    Parameters
    ----------
    command: Literal["build", "serve"]
        The command to run.

    Returns
    -------
    int
        The exit code of the command.

    """
    return COMMANDS[command]()


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command of the script.

    Parameters
    ----------
    argv: Sequence[str] | None
        The arguments of the command line, without the program name. ``None`` reads ``sys.argv``.

    Returns
    -------
    int
        The exit code of the command.

    """
    return int(app(None if argv is None else list(argv)))


if __name__ == "__main__":
    sys.exit(main())
