"""Fail when a line of the Rust or the Lean code is longer than the line length of the project.

Ruff wraps the Python code at 120 columns (``line-length`` in ``pyproject.toml``), and rustfmt wraps the Rust code at
the same width (``max_width`` in ``rustfmt.toml``). Rustfmt does not wrap a comment or a long string, and no tool wraps
the Lean code, so this check measures each line of the Rust and the Lean files that the project writes. The length is
a count of characters, not of bytes, because a Lean line holds many symbols of more than one byte (``∀``, ``≤``).

Run it as a module from the repo root: ``uv run python -m scripts.architecture.line_length``.
"""

import sys
from pathlib import Path

from scripts.architecture.size import GENERATED, LEAN_SKIPPED_PARTS, ROOT

LINE_LENGTH = 120
# every Rust file of the crates (sources, tests, build scripts), and the build output of cargo, which a tool writes
PATTERNS = ("rust/**/*.rs", "proofs/**/*.lean")
BUILD_OUTPUT = "target"


def long_lines(root: Path = ROOT) -> list[str]:
    """Find each line that is longer than ``LINE_LENGTH``.

    Parameters
    ----------
    root: Path
        The repo root.

    Returns
    -------
    list[str]
        One message for each long line, in path order.

    """
    problems: list[str] = []
    for pattern in PATTERNS:
        for path in sorted(root.glob(pattern)):
            relative = path.relative_to(root)
            skipped = BUILD_OUTPUT in relative.parts or LEAN_SKIPPED_PARTS.intersection(relative.parts)
            if skipped or relative.as_posix() in GENERATED:
                continue
            lines = path.read_text(encoding="utf-8").splitlines()
            problems += [
                f"{relative.as_posix()}:{number}: {len(line)} characters, and the limit is {LINE_LENGTH}. Wrap it."
                for number, line in enumerate(lines, start=1)
                if len(line) > LINE_LENGTH
            ]
    return problems


def main() -> int:
    """Report each long line.

    Returns
    -------
    int
        The process exit code: 0 if every line fits, 1 otherwise.

    """
    problems = long_lines(ROOT)
    for problem in problems:
        sys.stderr.write(f"{problem}\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
