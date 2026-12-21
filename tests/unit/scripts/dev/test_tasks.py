"""Tests of the script that runs a named group of development commands."""

import sys
from pathlib import Path

import pytest
from scripts.dev import tasks

PYTHON = sys.executable


def python_step(name: str, code: str) -> tasks.Step:
    return tasks.Step(name, (PYTHON, "-c", code))


def test_the_tail_keeps_only_the_last_lines() -> None:
    assert tasks.tail_of("one\ntwo\nthree\n", 2) == "two\nthree"


def test_the_baml_toolchain_comes_first_on_the_path_and_the_step_adds_its_variables() -> None:
    step = tasks.Step("x", ("x",), {"OPENROUTER_API_KEY": "unused"})
    environment = tasks.step_environment(step, {"PATH": "/usr/bin", "HOME": "/home"})
    assert environment["PATH"].split(":")[0] == str(tasks.BAML_BIN)
    assert environment["PATH"].endswith("/usr/bin")
    assert environment["OPENROUTER_API_KEY"] == "unused"
    assert environment["HOME"] == "/home"


def test_a_step_that_passes_logs_its_whole_output(tmp_path: Path) -> None:
    result = tasks.run_step(python_step("say", "print('hello')"), log_directory=tmp_path, task_name="demo")
    assert (result.passed, result.log_path.read_text(encoding="utf-8")) == (True, "hello\n")
    assert result.log_path == tmp_path / "demo-say.log"


def test_a_step_that_fails_keeps_its_exit_code_and_the_tail_of_both_streams(tmp_path: Path) -> None:
    code = "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"
    result = tasks.run_step(python_step("fail", code), log_directory=tmp_path, task_name="demo")
    assert (result.returncode, result.output_tail) == (3, "out\nerr")


def test_a_program_that_is_not_installed_fails_with_a_message_and_does_not_raise(tmp_path: Path) -> None:
    step = tasks.Step("missing", ("no-such-program-ebaml",))
    result = tasks.run_step(step, log_directory=tmp_path, task_name="demo")
    assert result.returncode == tasks.PROGRAM_NOT_FOUND
    assert "cannot start no-such-program-ebaml" in result.output_tail


def steps_with_a_failure() -> list[tasks.Step]:
    return [
        python_step("first", "pass"),
        python_step("second", "import sys; print('boom'); sys.exit(1)"),
        python_step("third", "pass"),
    ]


def test_every_step_runs_after_a_failure_by_default(tmp_path: Path) -> None:
    results = tasks.run_steps(steps_with_a_failure(), task_name="demo", log_directory=tmp_path)
    assert [result.passed for result in results] == [True, False, True]


def test_fail_fast_skips_the_steps_after_the_first_failure(tmp_path: Path) -> None:
    results = tasks.run_steps(steps_with_a_failure(), task_name="demo", fail_fast=True, log_directory=tmp_path)
    assert [result.step.name for result in results] == ["first", "second"]


def test_the_progress_lines_name_the_position_and_the_verdict_of_each_step(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tasks.run_steps(steps_with_a_failure()[:2], task_name="demo", log_directory=tmp_path)
    error_lines = capsys.readouterr().err.splitlines()
    assert error_lines[0] == "[1/2] first ..."
    assert error_lines[-1].startswith("[2/2] second: FAILED (exit 1) in ")


def test_the_report_shows_the_tail_of_the_failed_step_only(tmp_path: Path) -> None:
    results = tasks.run_steps(steps_with_a_failure(), task_name="demo", log_directory=tmp_path)
    report = tasks.format_report(results, planned_step_count=3)
    assert "boom" in report
    assert report.splitlines()[-1] == "2 of 3 steps passed"


def test_the_report_counts_the_steps_that_fail_fast_skipped(tmp_path: Path) -> None:
    results = tasks.run_steps(steps_with_a_failure(), task_name="demo", fail_fast=True, log_directory=tmp_path)
    report = tasks.format_report(results, planned_step_count=3)
    assert "1 step(s) skipped after the first failure" in report
    assert report.splitlines()[-1] == "1 of 3 steps passed"


def test_an_unknown_task_exits_with_2_and_names_the_tasks(capsys: pytest.CaptureFixture[str]) -> None:
    assert tasks.main(["run", "nothing"]) == 2
    assert "check" in capsys.readouterr().err


def test_the_list_shows_each_task_with_its_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert tasks.main(["list"]) == 0
    assert "    uv run pytest tests/unit\n" in capsys.readouterr().out


def test_a_task_that_passes_exits_with_0_and_one_that_fails_exits_with_1(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(tasks, "LOG_DIRECTORY", tmp_path)
    monkeypatch.setitem(tasks.TASKS, "good", tasks.Task("passes", (python_step("ok", "pass"),)))
    monkeypatch.setitem(tasks.TASKS, "bad", tasks.Task("fails", (python_step("no", "raise SystemExit(1)"),)))
    assert (tasks.main(["run", "good"]), tasks.main(["run", "bad"])) == (0, 1)


def test_the_check_task_contains_the_steps_of_the_tasks_that_it_combines() -> None:
    check = {step.name for step in tasks.TASKS["check"].steps}
    parts = ("sdk", "baml", "lint", "unit", "suites", "docs-examples")
    assert check == {step.name for part in parts for step in tasks.TASKS[part].steps}
