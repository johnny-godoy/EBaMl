"""Run Nagini on each module of ``src/ebaml`` that has contracts, and fail if one proof fails.

A contract is a comment line that starts with ``# @``, followed by a statement of ``nagini_contracts``, for example
``# @ Requires(0 <= position)``. Python skips the comment, so the contracts cost nothing at run time and the package
does not import Nagini. One contract can run over several such lines, because Python joins the lines inside
parentheses.

For each module, the script writes a copy in a temporary directory. The copy removes the marker ``# @`` and keeps the
indentation, and it adds the imports of ``nagini_contracts`` at the end, so each line of the copy has the line number
of the source. Nagini then proves each function against its contracts and proves that each loop with a
``MustTerminate`` invariant ends. The copy differs from the source only in these lines, so the proof is a proof of the
code that the package runs.

Run it from the repo root: ``uv run --only-group nagini python -m scripts.verification.nagini``. Nagini needs Java 11
or later.
"""

import re
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import attrs
import cyclopts

from scripts.fixed_command import run_fixed

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "ebaml"
MARKER = re.compile(r"^(?P<indent>[ \t]*)# @ ?", flags=re.MULTILINE)
CONTRACT_IMPORTS = (
    "from nagini_contracts.contracts import *  # noqa: F403 -- the names of the contracts\n"
    "from nagini_contracts.obligations import *  # noqa: F403 -- MustTerminate\n"
)


@attrs.frozen
class ModuleResult:
    """The outcome of Nagini for one module."""

    path: Path
    verified: bool
    output: str


def has_contracts(source: str) -> bool:
    """Tell whether a module holds a contract line.

    Parameters
    ----------
    source : str
        The text of the module.

    Returns
    -------
    bool
        True if a line starts with ``# @`` after its indentation.

    """
    return MARKER.search(source) is not None


def contract_modules(source_root: Path) -> list[Path]:
    """List the modules under a directory that hold a contract line.

    Parameters
    ----------
    source_root : Path
        The directory to search.

    Returns
    -------
    list[Path]
        The paths of the modules, in sorted order.

    """
    return sorted(path for path in source_root.rglob("*.py") if has_contracts(path.read_text(encoding="utf-8")))


def expand_contracts(source: str) -> str:
    """Turn each contract comment into a statement, and import the contracts at the end.

    Parameters
    ----------
    source : str
        The text of the module.

    Returns
    -------
    str
        The text that Nagini reads. Each line of the source keeps its line number.

    """
    body = MARKER.sub(r"\g<indent>", source)
    if not body.endswith("\n"):
        body += "\n"
    return body + CONTRACT_IMPORTS


def verify_module(path: Path) -> ModuleResult:
    """Run Nagini on the copy of one module with its contracts.

    Parameters
    ----------
    path : Path
        The module.

    Returns
    -------
    ModuleResult
        Whether Nagini proved every contract, and its output.

    """
    with tempfile.TemporaryDirectory(prefix="ebaml-nagini-") as directory:
        copy = Path(directory) / path.name
        copy.write_text(expand_contracts(path.read_text(encoding="utf-8")), encoding="utf-8")
        result = run_fixed([sys.executable, "-m", "nagini_translation.main", str(copy)], cwd=directory)
    output = (result.stdout + result.stderr).replace(str(copy), str(path.relative_to(ROOT)))
    return ModuleResult(path=path, verified=result.returncode == 0, output=output)


app: cyclopts.App = cyclopts.App(
    name="nagini",
    help=__doc__.splitlines()[0] if __doc__ else None,
    result_action="return_value",
)


@app.default
def nagini(*modules: Path) -> int:
    """Run Nagini on the modules with contracts.

    Parameters
    ----------
    *modules : Path
        The modules to verify. With none, the script verifies each module of ``src/ebaml`` that has a contract line.

    Returns
    -------
    int
        0 if Nagini proves every module, 1 otherwise.

    """
    paths = [path.resolve() for path in modules] or contract_modules(SOURCE)
    if not paths:
        sys.stderr.write("no module of src/ebaml has a contract line\n")
        return 1
    failed = 0
    for path in paths:
        result = verify_module(path)
        status = "verified" if result.verified else "FAILED"
        sys.stdout.write(f"{path.relative_to(ROOT)}: {status}\n")
        if not result.verified:
            failed += 1
            sys.stdout.write(result.output)
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run Nagini from the command line.

    Parameters
    ----------
    argv : Sequence[str] | None
        The arguments of the command line, without the program name. ``None`` reads ``sys.argv``.

    Returns
    -------
    int
        The exit code of the command.

    """
    return int(app(list(argv) if argv is not None else None))


if __name__ == "__main__":
    sys.exit(main())
