"""The questions of TalkToModel, asked to ``ebaml-chat``.

TalkToModel (Slack et al., 2023) parses a question into operations on a model and its data, and its user study scores
the answers to questions with one right answer. This suite asks one question for each kind of operation. The shipped
``ebaml-chat`` command answers, with an LLM that calls the tools of ``ebaml-mcp``, and the model gives the right answer.

Three kinds need something that the tools do not offer: a count of the rows, a count of the predictions of a group, and
the accuracy. They stay in the suite, because a person asks them too.

The chat runs with its default options, which cover the realistic values only. A sufficient reason is scored over every
value, so the suite asks those questions a second time with ``--min-support 0`` and reports the two scores apart.
"""

import itertools
import re
import sys
import tempfile
import warnings
from collections.abc import Sequence
from pathlib import Path

import attrs
import numpy as np
import polars as pl
from scripts.fixed_command import run_with_input

from benchmark.comparison.chat_client import ROOT, WRITER, NoReplyError, answered, cached_text
from benchmark.comparison.conversation_questions import (
    CANNOT_TELL,
    KINDS,
    REASON_KIND,
    UNSUPPORTED,
    Asked,
    Case,
    questions,
)
from benchmark.comparison.datasets import load
from benchmark.comparison.jobs import Estimate, estimate, run_threads, write_results
from benchmark.comparison.models import fitted, model_path
from benchmark.comparison.tables import SEED, split

DATASETS = ("diabetes", "german")
ROWS_PER_QUESTION = 2
DATA_ROWS = 100
TIMEOUT_SECONDS = 420
# what decides the answers of the chat: its prompt, its tools and the facts that they return
SOURCES = (
    ROOT / "baml_src" / "mcp_agent.baml",
    ROOT / "src" / "ebaml" / "mcp",
    ROOT / "src" / "ebaml" / "local",
)


@attrs.frozen
class _Job:
    """One question about one person, and whether the chat covers every value or the realistic ones."""

    dataset: str
    row: int
    kind: str
    every_value: bool = False


@attrs.frozen
class Answered:
    """The answer of the chat to one question.

    ``right_if_realistic`` says if a sufficient reason fixes the class for the realistic values.
    """

    dataset: str
    kind: str
    row: int
    question: str
    answer: str
    right: bool
    abstained: bool
    right_if_realistic: bool | None = None


def _chat(model: Path, data: Path, question: Asked, *, every_value: bool) -> str:
    text = (
        f"{question.text} The rows count from 0. End your reply with one line: ANSWER: followed by {question.form}."
        f" If the tools do not give the answer, write ANSWER: {CANNOT_TELL}."
    )
    # the entry point of the installed command ebaml-chat
    program = "from ebaml.mcp.chat import main; main()"
    command = [sys.executable, "-c", program, "--model", str(model), "--data", str(data)]
    command += ["--llm", f"openrouter/{WRITER}"]
    if every_value:
        command += ["--min-support", "0"]
    done = run_with_input(command, f"{text}\n\n", timeout_seconds=TIMEOUT_SECONDS)
    if done.returncode:
        raise NoReplyError(done.stderr[-200:])
    return answered(done.stdout)


def _answer(job: _Job) -> Answered:
    dataset, row = job.dataset, job.row
    data = split(load(dataset))
    model = fitted(dataset, data)
    rows = data.test.rows[np.random.default_rng(SEED).permutation(len(data.test.rows))[:DATA_ROWS]]
    question = questions(Case(model, data.training, rows, row))[KINDS.index(job.kind)]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rows.parquet"
        frame = pl.DataFrame({
            name: rows[:, position].astype(str if name in data.training.nominal else float)
            for position, name in enumerate(data.training.names)
        })
        frame.write_parquet(path)
        reply = cached_text(
            f"chat-{dataset}-{row}-{question.kind.replace(' ', '-')}{'-every-value' if job.every_value else ''}",
            lambda: _chat(model_path(dataset, pairs=0, refit=0), path, question, every_value=job.every_value),
            sources=SOURCES,
        )
    lines = re.findall(r"ANSWER:\s*(.+)", reply.replace("**", ""))
    answer = lines[-1].strip() if lines else ""
    return Answered(
        dataset,
        question.kind,
        row,
        question.text,
        answer,
        question.check(answer),
        CANNOT_TELL in answer.lower(),
        question.realistic_check(answer) if question.realistic_check else None,
    )


@attrs.frozen
class Summary:
    """The right answers of one kind of question."""

    kind: str
    asked: int
    right: int
    abstained: int


@attrs.frozen
class Results:
    """The summaries, the share of right answers, and each answer.

    ``every_value`` has the answers of the chat with ``--min-support 0``. No summary and no share counts them.
    """

    writer: str
    right: Estimate | None
    right_supported: Estimate | None
    summaries: list[Summary]
    answers: list[Answered]
    every_value: list[Answered]


def summarize(answers: Sequence[Answered], every_value: Sequence[Answered] = ()) -> Results:
    """Summarize the answers.

    Parameters
    ----------
    answers: Sequence[Answered]
        The answers of the chat with its default options.
    every_value: Sequence[Answered]
        The answers of the chat with ``--min-support 0``.

    Returns
    -------
    Results
        The results.

    """
    kinds = list(dict.fromkeys(answer.kind for answer in answers))
    groups = [[answer for answer in answers if answer.kind == kind] for kind in kinds]
    return Results(
        writer=WRITER,
        right=estimate([answer.right for answer in answers]),
        right_supported=estimate([answer.right for answer in answers if answer.kind not in UNSUPPORTED]),
        summaries=[
            Summary(kind, len(group), sum(item.right for item in group), sum(item.abstained for item in group))
            for kind, group in zip(kinds, groups, strict=True)
        ],
        answers=list(answers),
        every_value=list(every_value),
    )


def run(*, workers: int = 4, progress: bool = True) -> None:
    """Run the suite, and write its results. It needs ``OPENROUTER_API_KEY`` and uses a free model only.

    Parameters
    ----------
    workers: int
        The number of threads.
    progress: bool
        Whether to show a progress bar.

    """
    warnings.filterwarnings("ignore")
    people = list(itertools.product(DATASETS, range(ROWS_PER_QUESTION)))
    jobs = [_Job(dataset, row, kind) for (dataset, row), kind in itertools.product(people, KINDS)]
    strict = [_Job(dataset, row, REASON_KIND, every_value=True) for dataset, row in people]
    answers = run_threads(_answer, jobs + strict, threads=workers, progress=progress)
    write_results("conversation", summarize(answers[: len(jobs)], answers[len(jobs) :]))
