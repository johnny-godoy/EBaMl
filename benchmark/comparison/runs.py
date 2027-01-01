"""The log of every run with an LLM, also of the runs that failed or that nobody liked.

An LLM answers differently each time, so a suite that runs often enough gives any winner. A report is honest only if
it shows every run. So ``command.py`` writes a line to ``results/runs.jsonl`` before the first request and another one
at the end. It also keeps the result of each finished run in ``results/runs/``, because the next run replaces the file
that the reports read.

The log only grows. ``scripts/evidence/experiments.py`` fails if a line of ``main`` changes or goes away, and if a
result has replies that no logged run gave. The log cannot show a run on another machine whose line nobody committed.
For a run that costs money, GitHub keeps a record of its own (``.github/workflows/comparison-confirm.yml``).
"""

import datetime as dt
import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path

import attrs
import msgspec
from scripts.fixed_command import run_fixed

from benchmark.comparison.estimates import Estimate
from benchmark.comparison.evidence import replies_path
from benchmark.comparison.provenance import ROOT, file_digest

LOG_FILE = "runs.jsonl"
KEPT_DIR = "runs"


class Event(StrEnum):
    """What a line of the log says about its run."""

    STARTED = "started"
    FINISHED = "finished"
    FAILED = "failed"


@attrs.frozen
class RunEvent:
    """One line of the log.

    Attributes
    ----------
    run: str
        The name of the run. The lines of one run share it.
    event: Event
        What happened.
    suite: str
        The suite.
    commit: str
        The commit that was checked out.
    day: str
        The day in UTC, as ``YYYY-MM-DD``.
    plan: str
        The name of the plan, or an empty text for an exploratory run.
    plan_digest: str
        The SHA-256 of the plan.
    workflow: str
        The address of the GitHub Actions run, or an empty text.
    replies: str
        The SHA-256 of the replies of a finished run. It is empty for a run from before the replies were kept.
    kept: str
        Where the result of a finished run is: a file next to the log, or ``commit:path`` for an earlier run.
    headline: dict[str, float]
        The scores that the report of the suite starts with.
    served: dict[str, int]
        The number of replies of each model and provider, as the provider names them.
    tokens: dict[str, int]
        The number of tokens of the new replies, for each model and for the input and the output.
    error: str
        The class of the error of a failed run.

    """

    run: str
    event: Event
    suite: str
    commit: str
    day: str
    plan: str = ""
    plan_digest: str = ""
    workflow: str = ""
    replies: str = ""
    kept: str = ""
    headline: dict[str, float] = attrs.field(factory=dict)
    served: dict[str, int] = attrs.field(factory=dict)
    tokens: dict[str, int] = attrs.field(factory=dict)
    error: str = ""


@attrs.frozen
class _Row:
    source: str = ""
    method: str = ""
    correct: Estimate | None = None
    flips: Estimate | None = None


@attrs.frozen
class _Scored:
    method: str
    scores: dict[str, float]


@attrs.frozen
class _Result:
    summaries: list[_Row] = attrs.field(factory=list)
    right: Estimate | None = None
    outcomes: list[_Scored] = attrs.field(factory=list)


def _descriptions(result: _Result) -> dict[str, float]:
    return {row.source: row.correct.mean for row in result.summaries if row.correct is not None}


def _advice(result: _Result) -> dict[str, float]:
    groups = {
        row.method: [other for other in result.summaries if other.method == row.method] for row in result.summaries
    }
    return {
        method: sum(row.flips.mean for row in own if row.flips is not None) / len(own) for method, own in groups.items()
    }


def _conversation(result: _Result) -> dict[str, float]:
    return {"right": result.right.mean} if result.right is not None else {}


def _computed_facts(result: _Result) -> dict[str, float]:
    # a failure has no score, and it counts as 0
    methods = dict.fromkeys(outcome.method for outcome in result.outcomes)
    values = {
        name: [item.scores.get("valid", 0.0) for item in result.outcomes if item.method == name] for name in methods
    }
    return {name: sum(scores) / len(scores) for name, scores in values.items()}


# the scores that a reader compares between two runs of a suite
HEADLINES: Mapping[str, Callable[[_Result], dict[str, float]]] = {
    "descriptions": _descriptions,
    "advice": _advice,
    "conversation": _conversation,
    "computed_facts": _computed_facts,
    "computed_facts_rehearsal": _computed_facts,
}


def headline(suite: str, result: bytes) -> dict[str, float]:
    """Read the main scores of a result.

    Parameters
    ----------
    suite: str
        The suite.
    result: bytes
        The result file.

    Returns
    -------
    dict[str, float]
        The scores, or an empty mapping for a suite with no row in ``HEADLINES``.

    """
    if suite not in HEADLINES:
        return {}
    scores = HEADLINES[suite](msgspec.json.decode(result, type=_Result))
    return {name: round(score, 5) for name, score in scores.items()}


def parse_log(text: str) -> list[RunEvent]:
    """Read the lines of a log.

    Parameters
    ----------
    text: str
        The content of the file.

    Returns
    -------
    list[RunEvent]
        The events in their order.

    """
    return [msgspec.json.decode(line, type=RunEvent) for line in text.splitlines()]


def read_log(directory: Path) -> list[RunEvent]:
    """Read the log of a directory of results.

    Parameters
    ----------
    directory: Path
        The directory of the results.

    Returns
    -------
    list[RunEvent]
        The events, or an empty list if there is no log.

    """
    path = directory / LOG_FILE
    return parse_log(path.read_text(encoding="utf-8")) if path.exists() else []


def append(directory: Path, events: Sequence[RunEvent]) -> None:
    """Add lines at the end of the log.

    Parameters
    ----------
    directory: Path
        The directory of the results.
    events: Sequence[RunEvent]
        The events.

    """
    with (directory / LOG_FILE).open("ab") as log:
        log.writelines(msgspec.json.encode(event) + b"\n" for event in events)


def workflow_address() -> str:
    """Name the GitHub Actions run that executes this code.

    Returns
    -------
    str
        The address, or an empty text on another machine.

    """
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return ""
    return "{GITHUB_SERVER_URL}/{GITHUB_REPOSITORY}/actions/runs/{GITHUB_RUN_ID}".format_map(os.environ)


def start(directory: Path, suite: str, *, plan: str = "", plan_digest: str = "") -> RunEvent:
    """Log a run before its first request, so that a run that somebody stops leaves a trace.

    Parameters
    ----------
    directory: Path
        The directory of the results.
    suite: str
        The suite.
    plan: str
        The name of the plan, or an empty text for an exploratory run.
    plan_digest: str
        The SHA-256 of the plan.

    Returns
    -------
    RunEvent
        The first line of the run.

    """
    event = RunEvent(
        run=uuid.uuid4().hex[:12],
        event=Event.STARTED,
        suite=suite,
        commit=run_fixed(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True).stdout.strip(),
        day=dt.datetime.now(dt.UTC).date().isoformat(),
        plan=plan,
        plan_digest=plan_digest,
        workflow=workflow_address(),
    )
    append(directory, [event])
    return event


def finish(directory: Path, started: RunEvent, served: Mapping[str, int], tokens: Mapping[str, int]) -> None:
    """Log the end of a run, and keep its result.

    Parameters
    ----------
    directory: Path
        The directory of the results.
    started: RunEvent
        The first line of the run.
    served: Mapping[str, int]
        The number of replies of each model and provider.
    tokens: Mapping[str, int]
        The number of tokens of the new replies.

    """
    result = directory / f"{started.suite}.json"
    kept = f"{KEPT_DIR}/{started.suite}-{started.run}.json"
    (directory / KEPT_DIR).mkdir(exist_ok=True)
    (directory / kept).write_bytes(result.read_bytes())
    event = attrs.evolve(
        started,
        event=Event.FINISHED,
        replies=file_digest(replies_path(directory, started.suite)),
        kept=kept,
        headline=headline(started.suite, result.read_bytes()),
        served=dict(sorted(served.items())),
        tokens=dict(sorted(tokens.items())),
    )
    append(directory, [event])


def fail(directory: Path, started: RunEvent, error: BaseException) -> None:
    """Log a run that ended with an error or that a person stopped.

    Parameters
    ----------
    directory: Path
        The directory of the results.
    started: RunEvent
        The first line of the run.
    error: BaseException
        The error.

    """
    append(directory, [attrs.evolve(started, event=Event.FAILED, error=type(error).__name__)])
