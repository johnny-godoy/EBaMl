"""Tests for the split of the weekly mutation run into jobs."""

import sqlite3
from contextlib import closing
from pathlib import Path

import msgspec
import pytest
from scripts.mutation import plan, run


def make_session(path: Path, mutants: dict[str, int], skipped: int = 0) -> Path:
    session = path / "session.sqlite"
    with closing(sqlite3.connect(session)) as db, db:  # closing releases the file, db commits
        db.execute("CREATE TABLE mutation_specs (module_path VARCHAR, job_id VARCHAR PRIMARY KEY)")
        db.execute("CREATE TABLE work_results (job_id VARCHAR PRIMARY KEY, worker_outcome VARCHAR)")
        for module, count in mutants.items():
            db.executemany(
                "INSERT INTO mutation_specs VALUES (?, ?)",
                [(module, f"{module}-{number}") for number in range(count)],
            )
        first_module = next(iter(mutants))
        db.executemany(
            "INSERT INTO work_results VALUES (?, 'SKIPPED')",
            [(f"{first_module}-{number}",) for number in range(skipped)],
        )
    return session


def test_a_module_with_more_mutants_than_one_job_runs_splits_into_parts() -> None:
    # A plan by lines gave a module of 475 lines and 592 mutants one job, which stopped at its time limit.
    jobs = plan.plan_jobs({"src/ebaml/b.py": 2 * plan.MUTANTS_PER_JOB, "src/ebaml/a.py": plan.MUTANTS_PER_JOB + 1})
    assert [(job.module, job.part) for job in jobs] == [
        ("src/ebaml/a.py", "1/2"),
        ("src/ebaml/a.py", "2/2"),
        ("src/ebaml/b.py", "1/2"),
        ("src/ebaml/b.py", "2/2"),
    ]


def test_a_module_that_fits_one_job_is_not_split() -> None:
    assert plan.plan_jobs({"src/ebaml/a.py": plan.MUTANTS_PER_JOB}) == [plan.MutationJob("src/ebaml/a.py", "1/1")]


def test_the_count_leaves_out_the_mutants_that_the_pragma_filter_skipped(tmp_path: Path) -> None:
    session = make_session(tmp_path, {"src/ebaml/a.py": 5, "src/ebaml/b.py": 2}, skipped=3)
    assert plan.count_by_module(session) == {"src/ebaml/a.py": 2, "src/ebaml/b.py": 2}


def test_main_writes_the_matrix_of_the_modules_of_the_project(capsys: pytest.CaptureFixture[str]) -> None:
    assert plan.main() == 0
    matrix = msgspec.json.decode(capsys.readouterr().out)
    modules = {job["module"] for job in matrix}
    assert "src/ebaml/edit/gamchanger_export.py" in modules
    assert all((run.ROOT / module).is_file() for module in modules)
    assert [job["part"] for job in matrix if job["module"] == "src/ebaml/edit/gamchanger_export.py"] == ["1/2", "2/2"]


def test_main_fails_when_cosmic_ray_finds_no_mutant(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def init_session_without_mutants(session: Path) -> None:
        make_session(session.parent, {"a": 0})

    monkeypatch.setattr(run, "init_session", init_session_without_mutants)
    assert plan.main() == 1
    assert not capsys.readouterr().out
