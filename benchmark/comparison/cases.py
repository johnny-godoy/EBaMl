"""Keep the cases that a prompt was tuned on apart from the cases that test it.

A person who reads the answers about a row and then changes a prompt has fitted the prompt to that row. So each row
belongs to one of two parts for good, and the part follows from a hash of the row:

- A *development* case may be read, run and tuned on as often as anybody likes.
- A *held-out* case is for one run of a plan. ``results/seen_cases.json`` lists each case that an LLM answered about,
  and a listed case is a development case from then on.

The file holds hashes only, with no value of a person.
"""

import hashlib
import itertools
from collections.abc import Collection, Iterable, Iterator
from enum import StrEnum
from pathlib import Path

import msgspec

from benchmark.comparison.replies import Row

SEEN_FILE = "seen_cases.json"


class Part(StrEnum):
    """What a case may be used for."""

    DEVELOPMENT = "development"
    HELD_OUT = "held-out"


class TooFewCasesError(ValueError):
    """The dataset has fewer unused cases than the plan asks for."""


def case_key(dataset: str, row: Row) -> str:
    """Name a row. Two equal rows of a dataset have the same name, so a copy of a seen row is seen too.

    Parameters
    ----------
    dataset: str
        The dataset.
    row: Row
        The values of the row.

    Returns
    -------
    str
        A hash.

    """
    return hashlib.sha256(msgspec.json.encode([dataset, *(str(value) for value in row)])).hexdigest()[:16]


def part_of(key: str, seen: Collection[str]) -> Part:
    """Say what a case may be used for.

    Parameters
    ----------
    key: str
        The name of the case.
    seen: Collection[str]
        The names of the cases that an LLM answered about.

    Returns
    -------
    Part
        The part.

    """
    return Part.DEVELOPMENT if key in seen or int(key[-1], 16) % 2 == 0 else Part.HELD_OUT


def choose(dataset: str, rows: Iterable[Row], count: int, *, part: Part, seen: Collection[str]) -> list[Row]:
    """Take the first cases of a part. The order is fixed, so nobody can pick the easy ones.

    Parameters
    ----------
    dataset: str
        The dataset.
    rows: Iterable[Row]
        The rows that the plan allows, in the order of the test rows.
    count: int
        The number of cases.
    part: Part
        The part.
    seen: Collection[str]
        The names of the cases that an LLM answered about.

    Returns
    -------
    list[Row]
        The cases, each one once.

    Raises
    ------
    TooFewCasesError
        If the part has fewer cases. A plan with fewer cases needs a new power calculation.

    """

    def own() -> Iterator[Row]:
        taken: set[str] = set()
        for row in rows:
            key = case_key(dataset, row)
            if key not in taken and part_of(key, seen) is part:
                taken.add(key)
                yield row

    chosen = list(itertools.islice(own(), count))
    if len(chosen) < count:
        msg = f"{dataset} has {len(chosen)} {part} cases, and the plan asks for {count}"
        raise TooFewCasesError(msg)
    return chosen


def parse_seen(text: str) -> set[str]:
    """Read the content of the list of seen cases.

    Parameters
    ----------
    text: str
        The content of the file.

    Returns
    -------
    set[str]
        The names of the cases.

    """
    return set(msgspec.json.decode(text, type=list[str]))


def read_seen(directory: Path) -> set[str]:
    """Read the names of the cases that an LLM answered about.

    Parameters
    ----------
    directory: Path
        The directory of the results.

    Returns
    -------
    set[str]
        The names.

    """
    path = directory / SEEN_FILE
    return parse_seen(path.read_text(encoding="utf-8")) if path.exists() else set()


def add_seen(directory: Path, keys: Iterable[str]) -> None:
    """Add cases to the list. No function removes one.

    Parameters
    ----------
    directory: Path
        The directory of the results.
    keys: Iterable[str]
        The names of the cases.

    """
    text = msgspec.json.format(msgspec.json.encode(sorted(read_seen(directory) | set(keys))), indent=1)
    (directory / SEEN_FILE).write_bytes(text + b"\n")
