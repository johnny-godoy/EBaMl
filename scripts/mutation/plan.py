"""Split the weekly mutation run into jobs that finish inside their time limit.

The time of a job grows with its number of mutants, not with the number of lines of its module. So the plan counts the
mutants of each module as ``run.py`` does, and splits a module with more than ``MUTANTS_PER_JOB`` mutants into parts.
It writes the matrix of ``mutation-weekly.yml`` as JSON to standard output.

Usage: ``uv run python -m scripts.mutation.plan``.
"""

import math
import sqlite3
import sys
import tempfile
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path

import attrs
import msgspec

from scripts.mutation import run

# A job stops after 50 minutes. Up to 7 go to the tests on the unmutated code, and a mutant takes up to 7 seconds on a
# runner of GitHub, so 300 mutants take up to 35 minutes.
MUTANTS_PER_JOB = 300


@attrs.frozen
class MutationJob:
    """One job of the weekly run.

    Attributes
    ----------
    module: str
        The path of the module, relative to the project root.
    part: str
        The part of the mutants of the module that the job runs, as ``INDEX/COUNT``.

    """

    module: str
    part: str


def count_by_module(session: Path) -> dict[str, int]:
    """Count the mutants of each module of a session that the pragma filter did not skip.

    Parameters
    ----------
    session: Path
        The cosmic-ray session.

    Returns
    -------
    dict[str, int]
        The number of mutants, by the path of the module.

    """
    with closing(sqlite3.connect(session)) as db, db:  # closing releases the file, db commits
        query = (
            "SELECT module_path, COUNT(*) FROM mutation_specs WHERE job_id NOT IN "
            "(SELECT job_id FROM work_results WHERE worker_outcome = 'SKIPPED') GROUP BY module_path"
        )
        return dict(db.execute(query).fetchall())


def plan_jobs(mutant_counts: Mapping[str, int]) -> list[MutationJob]:
    """Give each module the jobs that its mutants need.

    Parameters
    ----------
    mutant_counts: Mapping[str, int]
        The number of mutants, by the path of the module.

    Returns
    -------
    list[MutationJob]
        The jobs, ordered by module and part.

    """
    jobs: list[MutationJob] = []
    for module, mutant_count in sorted(mutant_counts.items()):
        part_count = math.ceil(mutant_count / MUTANTS_PER_JOB)
        jobs.extend(MutationJob(module, f"{index}/{part_count}") for index in range(1, part_count + 1))
    return jobs


def main() -> int:
    """Write the matrix of the weekly run to standard output.

    Returns
    -------
    int
        The exit code: 1 if cosmic-ray finds no mutant, which means that the plan would run nothing.

    """
    with tempfile.TemporaryDirectory() as tmp:
        session = Path(tmp) / "session.sqlite"
        run.init_session(session)
        jobs = plan_jobs(count_by_module(session))
    if not jobs:
        sys.stderr.write("cosmic-ray found no mutant\n")
        return 1
    sys.stdout.write(msgspec.json.encode([attrs.asdict(job) for job in jobs]).decode() + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
