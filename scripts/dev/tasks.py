"""Run a named group of development commands, and report each step in one table.

``CLAUDE.md`` lists many commands, and a change needs several of them: generate the SDK, lint, run each test suite.
A task is a named list of such steps. This script runs the steps one after the other, keeps going after a failure, and
ends with one table that gives the status and the time of each step. Only the steps that failed show their last lines
of output. The complete output of each step goes to ``target/tasks/<task>-<step>.log``, so a reader opens a log only
when the tail is not enough.

Run it from the repo root:

- ``uv run python -m scripts.dev.tasks list`` shows the tasks and their steps.
- ``uv run python -m scripts.dev.tasks run check`` runs the task ``check``, the gate before a change is done.
- ``uv run python -m scripts.dev.tasks run unit --fail-fast`` stops at the first step that fails.

A step prints one line when it starts and one when it ends, on the error stream. The steps are slow and the number of
steps is known, so these lines tell a person or an agent that the run goes on. A bar would add nothing to them.
"""

import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import attrs
import cyclopts

from scripts.fixed_command import CommandResult, run_fixed

ROOT = Path(__file__).resolve().parents[2]
LOG_DIRECTORY = ROOT / "target" / "tasks"
BAML_BIN = Path.home() / ".baml" / "bin"
TAIL_LINES = 30
PROGRAM_NOT_FOUND = 127


@attrs.frozen
class Step:
    """One command of a task.

    Attributes
    ----------
    name : str
        The name of the step in the table and in the file name of its log.
    argv : tuple[str, ...]
        The program and its arguments. The runner starts it with no shell.
    environment : Mapping[str, str]
        Variables that the step adds to the environment.
    working_directory : Path
        The directory that the command runs in.

    """

    name: str
    argv: tuple[str, ...]
    environment: Mapping[str, str] = attrs.field(factory=dict)
    working_directory: Path = ROOT


@attrs.frozen
class Task:
    """A named list of steps.

    Attributes
    ----------
    description : str
        What the task checks, in one sentence.
    steps : tuple[Step, ...]
        The commands, in the order that they run.

    """

    description: str
    steps: tuple[Step, ...]


@attrs.frozen
class StepResult:
    """The outcome of one step.

    Attributes
    ----------
    step : Step
        The step that ran.
    returncode : int
        The exit code of the command. It is 127 if the program is not installed.
    seconds : float
        The time that the step took.
    log_path : Path
        The file with the complete output of the step.
    output_tail : str
        The last lines of the output.

    """

    step: Step
    returncode: int
    seconds: float
    log_path: Path
    output_tail: str

    @property
    def passed(self) -> bool:
        """Say whether the command ended with exit code 0."""
        return self.returncode == 0


SDK = (
    Step("baml generate", ("baml", "generate")),
    Step("baml fmt", ("baml", "fmt")),
    Step("baml check", ("baml", "check")),
)
BAML_TESTS = (
    # The offline tests use a scripted client, but BAML reads the variable when it loads the clients.
    Step("baml test (offline)", ("baml", "test", "-x", "root::Live"), {"OPENROUTER_API_KEY": "unused"}),
)
LINT = (Step("prek", ("prek", "run", "--all-files")),)
UNIT = (Step("unit tests", ("uv", "run", "pytest", "tests/unit")),)
SUITES = (
    Step(
        "integration, api and contract tests",
        ("uv", "run", "pytest", "tests/integration", "tests/api", "tests/contract", "--no-cov"),
    ),
)
DOC_EXAMPLES = (Step("doc examples", ("uv", "run", "pytest", "README.md", "docs", "src", "--no-cov")),)
RUST = (
    Step("cargo fmt", ("cargo", "fmt", "--all", "--check")),
    Step("cargo clippy", ("cargo", "clippy", "--workspace", "--all-targets", "--locked", "--", "-D", "warnings")),
    Step("cargo test", ("cargo", "test", "--workspace", "--locked")),
    Step(
        "cargo doc",
        ("cargo", "doc", "--workspace", "--no-deps", "--locked"),
        {"RUSTDOCFLAGS": "-D warnings"},
    ),
)
DOCS = (
    Step("docs build", ("uv", "run", "--group", "docs", "python", "-m", "scripts.docs.build")),
    Step("site tests", ("uv", "run", "--group", "docs", "pytest", "tests/site", "--no-cov")),
)
VERIFY = (
    Step("nagini", ("uv", "run", "--only-group", "nagini", "python", "-m", "scripts.verification.nagini")),
    Step("verus", ("uv", "run", "python", "-m", "scripts.verification.verus")),
)
MUTATION = (Step("mutation tests", ("uv", "run", "python", "scripts/mutation/run.py", "--base", "origin/main")),)

TASKS: dict[str, Task] = {
    "sdk": Task(
        "Generate the BAML SDK, format the BAML files and compile-check them. Run it after each .baml edit.",
        SDK,
    ),
    "baml": Task("The offline BAML tests, on a scripted client.", BAML_TESTS),
    "lint": Task("Every hook of prek: ruff, types, semgrep, layout, size, ignores, cargo fmt and clippy.", LINT),
    "unit": Task("The unit tests, with the 100 % coverage gate.", UNIT),
    "suites": Task("The integration, API and contract tests, against a local LLM server.", SUITES),
    "docs-examples": Task(
        "The code examples of the docs, the agent skill and the docstrings, with fake LLM replies.",
        DOC_EXAMPLES,
    ),
    "check": Task(
        "The gate before a change is done: the SDK, the BAML tests, prek, and every Python test suite.",
        SDK + BAML_TESTS + LINT + UNIT + SUITES + DOC_EXAMPLES,
    ),
    "rust": Task("Format, lint, test and document the Rust crates.", RUST),
    "docs": Task("Build the docs site and run the site tests (needs `npm ci --prefix tests/site`).", DOCS),
    "verify": Task("Prove the contracts of the Python code with Nagini and of rust/guards with Verus.", VERIFY),
    "mutation": Task("Mutation tests of the lines that differ from origin/main. Slow.", MUTATION),
}


def tail_of(text: str, line_count: int = TAIL_LINES) -> str:
    """Keep the last lines of a text.

    Parameters
    ----------
    text : str
        The text, usually the output of a command.
    line_count : int
        The number of lines to keep.

    Returns
    -------
    str
        The last ``line_count`` lines, joined by newlines.

    """
    return "\n".join(text.rstrip().splitlines()[-line_count:])


def step_environment(step: Step, base: Mapping[str, str]) -> dict[str, str]:
    """Build the environment of a step.

    The BAML toolchain comes first on ``PATH``, because older ``baml`` versions lack ``describe``.

    Parameters
    ----------
    step : Step
        The step, with the variables that it adds.
    base : Mapping[str, str]
        The environment of this process.

    Returns
    -------
    dict[str, str]
        The environment of the command.

    """
    environment = dict(base)
    environment["PATH"] = os.pathsep.join([str(BAML_BIN), base.get("PATH", "")])
    environment.update(step.environment)
    return environment


def run_step(step: Step, *, log_directory: Path, task_name: str) -> StepResult:
    """Run one step and write its complete output to a log file.

    Parameters
    ----------
    step : Step
        The step to run.
    log_directory : Path
        The directory for the log file.
    task_name : str
        The name of the task, for the name of the log file.

    Returns
    -------
    StepResult
        The exit code, the time, the log file and the last lines of the output.

    """
    log_directory.mkdir(parents=True, exist_ok=True)
    log_path = log_directory / f"{task_name}-{step.name.replace(' ', '-')}.log"
    start = time.perf_counter()
    try:
        result = run_fixed(
            step.argv,
            cwd=step.working_directory,
            env=step_environment(step, os.environ),
        )
    except OSError as error:
        result = CommandResult(
            returncode=PROGRAM_NOT_FOUND,
            stdout="",
            stderr=f"cannot start {step.argv[0]}: {error}\n",
        )
    seconds = time.perf_counter() - start
    output = result.stdout + result.stderr
    log_path.write_text(output, encoding="utf-8")
    return StepResult(
        step=step,
        returncode=result.returncode,
        seconds=seconds,
        log_path=log_path,
        output_tail=tail_of(output),
    )


def run_steps(
    steps: Sequence[Step],
    *,
    task_name: str,
    fail_fast: bool = False,
    log_directory: Path = LOG_DIRECTORY,
) -> list[StepResult]:
    """Run the steps in order, and report the start and the end of each on the error stream.

    Parameters
    ----------
    steps : Sequence[Step]
        The steps of the task.
    task_name : str
        The name of the task, for the log files.
    fail_fast : bool
        If ``True``, stop after the first step that fails. Otherwise run every step, so that one run shows every
        failure.
    log_directory : Path
        The directory for the log files.

    Returns
    -------
    list[StepResult]
        The results of the steps that ran, in order.

    """
    results: list[StepResult] = []
    for position, step in enumerate(steps, start=1):
        sys.stderr.write(f"[{position}/{len(steps)}] {step.name} ...\n")
        result = run_step(step, log_directory=log_directory, task_name=task_name)
        results.append(result)
        verdict = "ok" if result.passed else f"FAILED (exit {result.returncode})"
        sys.stderr.write(f"[{position}/{len(steps)}] {step.name}: {verdict} in {result.seconds:.1f} s\n")
        if fail_fast and not result.passed:
            break
    return results


def format_report(results: Sequence[StepResult], *, planned_step_count: int) -> str:
    """Write the table of the results, then the tail of the output of each failed step.

    Parameters
    ----------
    results : Sequence[StepResult]
        The results of the steps that ran.
    planned_step_count : int
        The number of steps of the task. A step that did not run, because of ``fail_fast``, shows as skipped.

    Returns
    -------
    str
        The report. The last line says how many steps passed.

    """
    name_width = max((len(result.step.name) for result in results), default=0)
    lines = [
        f"{'passed' if result.passed else 'FAILED':6}  {result.step.name:<{name_width}}  {result.seconds:7.1f} s"
        for result in results
    ]
    skipped_count = planned_step_count - len(results)
    if skipped_count:
        lines.append(f"{skipped_count} step(s) skipped after the first failure")
    for result in results:
        if not result.passed:
            lines.extend(
                [
                    "",
                    f"--- {result.step.name}: exit {result.returncode}, last {TAIL_LINES} lines of {result.log_path}",
                    result.output_tail,
                ],
            )
    passed_count = sum(result.passed for result in results)
    lines.extend(["", f"{passed_count} of {planned_step_count} steps passed"])
    return "\n".join(lines)


app: cyclopts.App = cyclopts.App(
    name="tasks",
    help=__doc__.splitlines()[0] if __doc__ else None,
    result_action="return_value",
)


@app.command(name="list")
def list_tasks() -> int:
    """Show each task with its description and its steps.

    Returns
    -------
    int
        Always 0.

    """
    for name, task in TASKS.items():
        sys.stdout.write(f"{name}: {task.description}\n")
        sys.stdout.writelines(f"    {' '.join(step.argv)}\n" for step in task.steps)
    return 0


@app.command(name="run")
def run_task(name: str, *, fail_fast: bool = False) -> int:
    """Run the steps of a task, and print one table of the results.

    Parameters
    ----------
    name : str
        The name of the task. ``list`` shows the names.
    fail_fast : bool
        Stop after the first step that fails, and skip the rest.

    Returns
    -------
    int
        0 if every step passed, 1 if a step failed, 2 if the task does not exist.

    """
    task = TASKS.get(name)
    if task is None:
        sys.stderr.write(f"unknown task {name!r}; the tasks are: {', '.join(TASKS)}\n")
        return 2
    results = run_steps(task.steps, task_name=name, fail_fast=fail_fast)
    sys.stdout.write(format_report(results, planned_step_count=len(task.steps)) + "\n")
    return 0 if all(result.passed for result in results) else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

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
