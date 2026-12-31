"""Fail when the log of the LLM runs hides a run, or when a plan changed after its run.

Someone who runs a suite until it gives the wanted winner, or who changes the hypothesis after a look at the scores, can
show almost anything. This check makes both visible in ``benchmark/comparison/``. It fails when:

- a line of ``results/runs.jsonl`` that ``main`` has is changed or missing,
- a run ends in the log with no start, or its kept result is missing,
- the result of a suite with an LLM comes from replies that no logged run gave,
- a case of ``results/seen_cases.json`` that ``main`` has is missing, so that it could test a prompt again,
- a plan that is ready leaves a choice open, or a plan differs from the version that its run followed.

It finds mistakes and shortcuts in the repository. It cannot see a run on another machine that nobody committed.

Run it from the repo root: ``uv run python -m scripts.evidence.experiments [--base origin/main]``.
"""

import sys
from collections.abc import Collection, Iterator, Sequence
from pathlib import Path

import cyclopts
import msgspec
from benchmark.comparison.cases import SEEN_FILE, read_seen
from benchmark.comparison.command import PLAN_SUITES
from benchmark.comparison.jobs import RESULTS_DIR
from benchmark.comparison.plans import PLANS_DIR, PlanError, Status, plan_digest, plan_problems, read_plan
from benchmark.comparison.provenance import ROOT, SOURCES, read_provenance
from benchmark.comparison.runs import LOG_FILE, Event, RunEvent, read_log

from scripts.fixed_command import run_fixed

app: cyclopts.App = cyclopts.App(name="experiments", help=__doc__.splitlines()[0], result_action="return_value")


def _committed(base: str, name: str) -> str:
    path = (RESULTS_DIR / name).relative_to(ROOT).as_posix()
    # a base with no such file has nothing to lose, and a shallow clone has no base
    return run_fixed(["git", "show", f"{base}:{path}"], cwd=ROOT).stdout


def history_problems(committed_log: str, log: str, committed_seen: Collection[str], seen: Collection[str]) -> list[str]:
    """Check that the log and the list of the seen cases only grow.

    Parameters
    ----------
    committed_log: str
        The log of the base revision.
    log: str
        The current log.
    committed_seen: Collection[str]
        The seen cases of the base revision.
    seen: Collection[str]
        The current ones.

    Returns
    -------
    list[str]
        The problems.

    """
    lines = set(log.splitlines())
    lost = [line for line in committed_log.splitlines() if line not in lines]
    problems = [f"{LOG_FILE}: a logged run is changed or missing. Restore this line: {line}" for line in lost]
    if missing := set(committed_seen) - set(seen):
        problems.append(f"{SEEN_FILE}: {len(missing)} cases are missing. An LLM answered about them, so restore them.")
    return problems


def log_problems(events: Sequence[RunEvent], directory: Path) -> list[str]:
    """Check that the log explains each result of a suite with an LLM.

    Parameters
    ----------
    events: Sequence[RunEvent]
        The log.
    directory: Path
        The directory of the results.

    Returns
    -------
    list[str]
        The problems.

    """
    started = {event.run for event in events if event.event is Event.STARTED}
    problems = []
    for event in events:
        # an earlier run has its result in a commit, and it is from before the log
        if event.event is Event.STARTED or ":" in event.kept:
            continue
        if event.run not in started:
            problems.append(f"{LOG_FILE}: the run {event.run} ends with no start")
        if event.event is Event.FINISHED and not (directory / event.kept).is_file():
            problems.append(f"{LOG_FILE}: the result {event.kept} of the run {event.run} is missing")
    known = {(event.suite, event.replies) for event in events if event.event is Event.FINISHED}
    problems += [
        f"{suite}: no logged run gave the replies of this result. Commit the log with the result."
        for suite, made in read_provenance(directory).items()
        if suite in SOURCES and (suite, made.replies) not in known
    ]
    return problems


def _plan_problems(path: Path, events: Sequence[RunEvent]) -> Iterator[str]:
    try:
        plan = read_plan(path)
    except PlanError as error:
        yield str(error)
        return
    if plan.status is Status.READY:
        yield from (f"{path.name}: {problem}" for problem in plan_problems(plan, list(PLAN_SUITES)))
    if any(event.plan == path.stem and event.plan_digest != plan_digest(path) for event in events):
        yield f"{path.name}: the plan changed after a run. Restore it, and write a new plan for a new question."


def problems_of(events: Sequence[RunEvent], results: Path, plans: Path) -> list[str]:
    """Check the log and the plans of the working tree.

    Parameters
    ----------
    events: Sequence[RunEvent]
        The log.
    results: Path
        The directory of the results.
    plans: Path
        The directory of the plans.

    Returns
    -------
    list[str]
        The problems.

    """
    problems = log_problems(events, results)
    for path in sorted(plans.glob("*.yml")):
        problems += _plan_problems(path, events)
    planned = {event.plan for event in events if event.plan}
    names = {path.stem for path in plans.glob("*.yml")}
    return problems + [f"{name}: the plan of a logged run is missing" for name in sorted(planned - names)]


@app.default
def check(*, base: str = "origin/main") -> int:
    """Check the log of the runs and the plans.

    Parameters
    ----------
    base: str
        The revision whose log must stay.

    Returns
    -------
    int
        The process exit code: 0 with no problem, 1 otherwise.

    """
    path = RESULTS_DIR / LOG_FILE
    log = path.read_text(encoding="utf-8") if path.exists() else ""
    committed_seen = msgspec.json.decode(_committed(base, SEEN_FILE) or "[]", type=list[str])
    problems = history_problems(_committed(base, LOG_FILE), log, committed_seen, read_seen(RESULTS_DIR))
    problems += problems_of(read_log(RESULTS_DIR), RESULTS_DIR, PLANS_DIR)
    for problem in problems:
        sys.stderr.write(f"{problem}\n")
    return 1 if problems else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command.

    Parameters
    ----------
    argv: Sequence[str] | None
        The arguments, or ``None`` for those of the process.

    Returns
    -------
    int
        The process exit code.

    """
    code: int = app(None if argv is None else list(argv))
    return code


if __name__ == "__main__":
    sys.exit(main())
