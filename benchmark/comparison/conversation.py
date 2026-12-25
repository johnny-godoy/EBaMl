"""The questions of TalkToModel, asked to ``ebaml-chat``.

TalkToModel (Slack et al., 2023) parses a question into operations on a model and its data, and its user study scores
the answers to questions with one right answer. This suite asks one question for each kind of operation. The shipped
``ebaml-chat`` command answers, with an LLM that calls the tools of ``ebaml-mcp``, and the model gives the right answer.

Three kinds need something that the tools do not offer: a count of the rows, a count of the predictions of a group, and
the accuracy. They stay in the suite, because a person asks them too.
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
from benchmark.comparison.conversation_questions import CANNOT_TELL, UNSUPPORTED, Asked, Case, questions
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
class Answered:
    """The answer of the chat to one question."""

    dataset: str
    kind: str
    row: int
    question: str
    answer: str
    right: bool
    abstained: bool


def _chat(model: Path, data: Path, question: Asked) -> str:
    text = (
        f"{question.text} The rows count from 0. End your reply with one line: ANSWER: followed by {question.form}."
        f" If the tools do not give the answer, write ANSWER: {CANNOT_TELL}."
    )
    # the entry point of the installed command ebaml-chat
    program = "from ebaml.mcp.chat import main; main()"
    command = [sys.executable, "-c", program, "--model", str(model), "--data", str(data)]
    command += ["--llm", f"openrouter/{WRITER}"]
    done = run_with_input(command, f"{text}\n\n", timeout_seconds=TIMEOUT_SECONDS)
    if done.returncode:
        raise NoReplyError(done.stderr[-200:])
    return answered(done.stdout)


def _answer(job: tuple[str, int, int]) -> Answered:
    dataset, row, number = job
    data = split(load(dataset))
    model = fitted(dataset, data)
    rows = data.test.rows[np.random.default_rng(SEED).permutation(len(data.test.rows))[:DATA_ROWS]]
    question = questions(Case(model, data.training, rows, row))[number]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rows.parquet"
        frame = pl.DataFrame({
            name: rows[:, position].astype(str if name in data.training.nominal else float)
            for position, name in enumerate(data.training.names)
        })
        frame.write_parquet(path)
        reply = cached_text(
            f"chat-{dataset}-{row}-{question.kind.replace(' ', '-')}",
            lambda: _chat(model_path(dataset, pairs=0, refit=0), path, question),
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
    """The summaries, the share of right answers, and each answer."""

    writer: str
    right: Estimate | None
    right_supported: Estimate | None
    summaries: list[Summary]
    answers: list[Answered]


def summarize(answers: Sequence[Answered]) -> Results:
    """Summarize the answers.

    Parameters
    ----------
    answers: Sequence[Answered]
        The answers.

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
    kinds = 13
    jobs = list(itertools.product(DATASETS, range(ROWS_PER_QUESTION), range(kinds)))
    write_results("conversation", summarize(run_threads(_answer, jobs, threads=workers, progress=progress)))
