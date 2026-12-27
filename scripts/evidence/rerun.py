"""Fail when a second run of a comparison suite gives other numbers than the committed result.

This is the one check that a made-up number cannot pass. Every suite with no LLM has fixed seeds, so a second run of it
gives the same scores. CI runs the suites, which write their results over the committed ones, and then this check
compares each file with its version in git:

.. code-block:: bash

    uv run --group comparison python benchmark/run.py comparison graph_texts reasons model_kinds
    uv run python -m scripts.evidence.rerun graph_texts reasons reason_example model_kinds

A suite with an LLM makes its result again from the saved replies (``--replay``), so its scores must be equal too.

Some values change from run to run, so the check leaves them out: each time in seconds, the scores of the methods of
``UNSTABLE``, and the rows of the robust setting that reach the time limit of the solver (``_reaches_the_limit``).
"""

import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import cyclopts
import msgspec
from benchmark.comparison.jobs import RESULTS_DIR
from benchmark.comparison.provenance import ROOT

from scripts.fixed_command import run_fixed

# a result holds 5 digits after the point, and another processor can round the last one in the other direction
TOLERANCE = 2e-5
TIME = "seconds"
# The methods whose scores change from run to run, with the reason.
UNSTABLE: Mapping[str, str] = {
    "dice-genetic": "DiCE draws at random with no seed, and some calls reach the time limit",
    "dice-kdtree": "many calls reach the time limit, and their number depends on the speed of the machine",
}
# The solver returns its best plan when its time ends, so a faster machine finds other plans in the rows below. A second
# run of the whole suite repeated every other row of the robust setting, so the check still covers those.
ROBUST = frozenset({"ebaml-robust", "ebaml-robust-shortcut"})
SLOW_SCENARIO = "five-plans"
SLOW_DATASETS = frozenset({"lending-club", "taiwan"})
SHOWN = 20

type Value = float | str | list[Value] | dict[str, Value] | None

app: cyclopts.App = cyclopts.App(name="rerun", help=__doc__.splitlines()[0], result_action="return_value")


def _reaches_the_limit(row: Mapping[str, Value]) -> bool:
    slow = row.get("scenario") == SLOW_SCENARIO or row.get("dataset") in SLOW_DATASETS
    return row.get("method") in ROBUST and slow


def stable_values(value: Value, place: str = "") -> Iterator[tuple[str, float | str | None]]:
    """List the values of a result that each run must repeat.

    Parameters
    ----------
    value: Value
        The parsed result, or a part of it.
    place: str
        The path to the part.

    Yields
    ------
    tuple[str, float | str | None]
        The path to a value, and the value.

    """
    match value:
        case dict():
            if value.get("method") in UNSTABLE or _reaches_the_limit(value):
                return
            for key, item in value.items():
                if TIME not in key:
                    yield from stable_values(item, f"{place}.{key}")
        case list():
            yield f"{place}.length", len(value)
            for position, item in enumerate(value):
                yield from stable_values(item, f"{place}[{position}]")
        case _:
            yield place, value


def _same(first: float | str | None, second: float | str | None) -> bool:
    if isinstance(first, float | int) and isinstance(second, float | int):
        return abs(first - second) <= TOLERANCE
    return first == second


def differences(committed: Value, again: Value) -> list[str]:
    """Compare two runs of a suite.

    Parameters
    ----------
    committed: Value
        The committed result.
    again: Value
        The result of the second run.

    Returns
    -------
    list[str]
        One message for each value that differs.

    """
    before, after = dict(stable_values(committed)), dict(stable_values(again))
    missing = "no value"
    return [
        f"{place}: committed {before.get(place, missing)}, second run {after.get(place, missing)}"
        for place in dict.fromkeys([*before, *after])
        if not _same(before.get(place, missing), after.get(place, missing))
    ]


@app.default
def check(*suites: str, base: str = "HEAD", directory: Path = RESULTS_DIR) -> int:
    """Compare the results of the working tree with the committed ones.

    Parameters
    ----------
    suites: str
        The names of the results, for example ``reasons``.
    base: str
        The revision with the committed results.
    directory: Path
        The directory of the results of the second run.

    Returns
    -------
    int
        The process exit code: 0 if the runs agree, 1 otherwise.

    """
    failed = False
    for suite in suites:
        path = f"{RESULTS_DIR.relative_to(ROOT).as_posix()}/{suite}.json"
        committed = run_fixed(["git", "show", f"{base}:{path}"], cwd=ROOT, check=True).stdout
        found = differences(
            msgspec.json.decode(committed),
            msgspec.json.decode((directory / f"{suite}.json").read_bytes()),
        )
        failed = failed or bool(found)
        sys.stdout.write(f"{suite}: {len(found)} values differ\n")
        sys.stdout.writelines(f"  {line}\n" for line in found[:SHOWN])
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command.

    Parameters
    ----------
    argv: Sequence[str] | None
        The arguments. The default reads the command line.

    Returns
    -------
    int
        The process exit code.

    """
    return int(app(None if argv is None else list(argv)))


if __name__ == "__main__":
    sys.exit(main())
