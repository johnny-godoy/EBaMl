"""Fail on a number in a comparison report that nobody can trace.

A report reads each measured number from a result file (``#percent(data.right.mean)``). A number that a person or an
agent types can be wrong, and no rerun finds it. So each typed number needs an entry in
``benchmark/comparison/reports/numbers.yml`` that names the phrase and its source:

.. code-block:: yaml

    - text: at most 5000 training rows
      source: benchmark/comparison/fit_quality.py::TRAINING_ROWS
    - text: 91.8 %, against 66.1 %
      source: "@talktomodel"
      place: Table 5

A source is a constant of the code (``path::NAME``), a file that holds the number (``path``), or a paper of
``references.yml`` with the place in it. The check reads the constant and the file, so a wrong number fails. It cannot
read a paper, so a reviewer checks those entries. A measured number with no result file has no valid source. Save the
run as a result, or remove the number.

Run it from the repo root: ``uv run python -m scripts.evidence.numbers``.
"""

import ast
import itertools
import re
import sys
from collections.abc import Collection, Iterator, Sequence
from pathlib import Path

import attrs
import msgspec
import yaml

from scripts.evidence.typst_text import TypedNumber, typed_numbers

ROOT = Path(__file__).resolve().parents[2]
REPORTS = Path("benchmark/comparison/reports")
_FEWEST_LETTERS = 3
_ROUNDING = 1e-9


@attrs.frozen
class Source:
    """Where the numbers of a phrase come from.

    Attributes
    ----------
    text: str
        The phrase, as a report writes it. A line break counts as a space.
    source: str
        ``path::NAME``, ``path`` or ``@reference``.
    place: str
        The table, the section or the page of a paper.

    """

    text: str
    source: str
    place: str = ""

    def pattern(self) -> re.Pattern[str]:
        """Build the pattern that finds the phrase.

        Returns
        -------
        re.Pattern[str]
            The pattern, with any white space between the words.

        """
        return re.compile(r"\s+".join(re.escape(word) for word in self.text.split()))


def _value(text: str) -> float:
    return float(text.replace(",", ""))


def _constants(code: str, name: str) -> list[float]:
    """List the numbers that a module assigns to a name.

    Returns
    -------
    list[float]
        The numbers of each assignment to the name, also inside a class or a tuple.

    """
    assigned = [
        node.value
        for node in ast.walk(ast.parse(code))
        if (isinstance(node, ast.Assign) and any(ast.unparse(target) == name for target in node.targets))
        or (isinstance(node, ast.AnnAssign) and ast.unparse(node.target) == name)
    ]
    return [
        float(part.value)
        for value in assigned
        if value is not None
        for part in ast.walk(value)
        if isinstance(part, ast.Constant) and isinstance(part.value, int | float)
    ]


def _holds(numbers: Collection[float], typed: str) -> bool:
    # the code holds 0.95 where a report writes 95 %
    wanted = (_value(typed), _value(typed) / 100)
    return any(abs(number - value) < _ROUNDING for number, value in itertools.product(numbers, wanted))


def source_problem(entry: Source, typed: Sequence[str], references: Collection[str], root: Path) -> str:
    """Check that a source holds the numbers of its phrase.

    Parameters
    ----------
    entry: Source
        The entry.
    typed: Sequence[str]
        The numbers of the phrase.
    references: Collection[str]
        The keys of ``references.yml``.
    root: Path
        The root of the repository.

    Returns
    -------
    str
        The problem, or an empty text.

    """
    if entry.source.startswith("@"):
        known = entry.source.removeprefix("@") in references
        return "" if known and entry.place else "a paper needs a key of references.yml and a place"
    name, _, constant = entry.source.partition("::")
    path = root / name
    if not path.is_file():
        return f"there is no file {name}"
    text = path.read_text(encoding="utf-8")
    if constant:
        numbers = _constants(text, constant)
        missing = [number for number in typed if not _holds(numbers, number)]
    else:
        plain = text.replace("_", "")
        missing = [number for number in typed if not re.search(rf"(?<![\d.]){re.escape(number)}(?!\.?\d)", plain)]
    return f"{entry.source} does not hold {', '.join(missing)}" if missing else ""


def _inside(number: TypedNumber, spans: Sequence[tuple[int, int]]) -> bool:
    return any(start <= number.position < end for start, end in spans)


def report_problems(name: str, text: str, entries: Sequence[Source]) -> Iterator[str]:
    """List the typed numbers of a report that no entry covers.

    Parameters
    ----------
    name: str
        The name of the report.
    text: str
        Its Typst code.
    entries: Sequence[Source]
        The entries of ``numbers.yml``.

    Yields
    ------
    str
        One message for each number.

    """
    spans = [match.span() for entry in entries for match in entry.pattern().finditer(text)]
    for number in typed_numbers(text):
        if not _inside(number, spans):
            yield (
                f"{name}:{number.line}: the number {number.text} is typed and has no source. Read it from a result, "
                "or name its source in numbers.yml."
            )


def entry_problems(
    entries: Sequence[Source],
    texts: Sequence[str],
    references: Collection[str],
    root: Path,
) -> list[str]:
    """Check each entry of ``numbers.yml``.

    Parameters
    ----------
    entries: Sequence[Source]
        The entries.
    texts: Sequence[str]
        The Typst code of each report.
    references: Collection[str]
        The keys of ``references.yml``.
    root: Path
        The root of the repository.

    Returns
    -------
    list[str]
        One message for each entry with a problem.

    """
    problems = []
    for entry in entries:
        label = f"numbers.yml: {entry.text!r}"
        typed = [number.text for number in typed_numbers(entry.text)]
        if sum(character.isalpha() for character in entry.text) < _FEWEST_LETTERS or not typed:
            problems.append(f"{label}: give a phrase with a number and with words, so that it covers one claim only")
        elif not any(entry.pattern().search(text) for text in texts):
            problems.append(f"{label}: no report has this phrase. Remove the entry.")
        elif problem := source_problem(entry, typed, references, root):
            problems.append(f"{label}: {problem}")
    return problems


def check(reports: Path, root: Path) -> list[str]:
    """Check every typed number of the reports.

    Parameters
    ----------
    reports: Path
        The directory of the reports.
    root: Path
        The root of the repository.

    Returns
    -------
    list[str]
        The problems.

    """
    entries = msgspec.convert(yaml.safe_load((reports / "numbers.yml").read_text(encoding="utf-8")), list[Source])
    references = yaml.safe_load((reports / "references.yml").read_text(encoding="utf-8"))
    texts = {path.name: path.read_text(encoding="utf-8") for path in sorted(reports.glob("*.typ"))}
    problems = entry_problems(entries, list(texts.values()), references, root)
    for name, text in texts.items():
        problems += report_problems(name, text, entries)
    return problems


def main() -> int:
    """Report each number with no source.

    Returns
    -------
    int
        The process exit code: 0 if each number has a source, 1 otherwise.

    """
    problems = check(ROOT / REPORTS, ROOT)
    for problem in problems:
        sys.stderr.write(f"{problem}\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
