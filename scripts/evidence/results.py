"""Fail when a result of the comparison benchmark is older than what it measures, or was changed by hand.

The reports and the documentation read their numbers from ``benchmark/comparison/results/``. Each run records how it
was made in ``provenance.json`` of that directory. This check fails when:

- a result has no record, or a record has no result,
- a result file, or the file with the replies of its LLM, is not the file that its run wrote,
- ``uv.lock`` names another version of a compared package than the run used,
- a prompt or the code behind a text of an LLM changed after the run.

The last two make a result old. Run the suite again, or name it in ``pending.json``, so that the reports show it as work
in progress. The code behind a suite with no LLM needs no such check, because CI runs these suites again
(``scripts/evidence/rerun.py``). A record can be written by hand, so this check finds mistakes and not fraud.

Run it from the repo root: ``uv run python -m scripts.evidence.results``.
"""

import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path

from benchmark.comparison.cases import SEEN_FILE
from benchmark.comparison.evidence import replies_path
from benchmark.comparison.jobs import PENDING_FILE, RESULTS_DIR, read_pending
from benchmark.comparison.provenance import (
    PACKAGES,
    PROVENANCE_FILE,
    ROOT,
    SOURCES,
    Provenance,
    file_digest,
    read_provenance,
    source_fingerprint,
)

HOW_TO_FIX = "Run the suite again, or add it to pending.json with the reason (benchmark/comparison/README.md)"


def locked_versions(lock_text: str) -> dict[str, str]:
    """Read the version of each package.

    Parameters
    ----------
    lock_text: str
        The content of ``uv.lock``.

    Returns
    -------
    dict[str, str]
        The locked version by the name of the package.

    """
    return {package["name"]: package.get("version", "") for package in tomllib.loads(lock_text)["package"]}


def age_problems(suite: str, made: Provenance, locked: Mapping[str, str]) -> list[str]:
    """Say why a result is old.

    Parameters
    ----------
    suite: str
        The name of the suite.
    made: Provenance
        The record of its run.
    locked: Mapping[str, str]
        The locked version by the name of the package.

    Returns
    -------
    list[str]
        One message for each cause. It is empty for a current result.

    """
    problems = [
        f"{suite}: it ran with {name} {made.packages.get(name)}, and uv.lock has {locked.get(name)}. {HOW_TO_FIX}."
        for name in PACKAGES.get(suite, ())
        if made.packages.get(name) != locked.get(name)
    ]
    if made.sources != source_fingerprint(suite):
        problems.append(f"{suite}: a prompt or the code behind its texts changed after the run. {HOW_TO_FIX}.")
    return problems


def result_problems(directory: Path, locked: Mapping[str, str]) -> list[str]:
    """Check each result against its record.

    Parameters
    ----------
    directory: Path
        The directory of the results.
    locked: Mapping[str, str]
        The locked version by the name of the package.

    Returns
    -------
    list[str]
        The problems.

    """
    records = read_provenance(directory)
    pending = read_pending(directory)
    results = {
        path.stem: path
        for path in directory.glob("*.json")
        if path.name not in {PENDING_FILE, PROVENANCE_FILE, SEEN_FILE}
    }
    problems = [f"{suite}: provenance.json has a record, but there is no result." for suite in records.keys() - results]
    for suite, path in results.items():
        if suite not in records:
            problems.append(f"{suite}: provenance.json has no record. Write a result with a run of its suite only.")
            continue
        if records[suite].digest != file_digest(path):
            problems.append(
                f"{suite}: the file is not the one that its run wrote. Do not edit a result: run the suite.",
            )
        replies = replies_path(directory, suite)
        if suite in SOURCES and (not replies.exists() or records[suite].replies != file_digest(replies)):
            problems.append(f"{suite}: the replies of its run are missing or edited. Run the suite again.")
        if suite not in pending:
            problems += age_problems(suite, records[suite], locked)
    return sorted(problems)


def main() -> int:
    """Report each result that is old or changed.

    Returns
    -------
    int
        The process exit code: 0 if each result is current, 1 otherwise.

    """
    locked = locked_versions((ROOT / "uv.lock").read_text(encoding="utf-8"))
    problems = result_problems(RESULTS_DIR, locked)
    for problem in problems:
        sys.stderr.write(f"{problem}\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
