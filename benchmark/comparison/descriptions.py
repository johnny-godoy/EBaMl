"""The comparison of the descriptions of a graph: TalkToEBM and EBaMl with the same LLM, scored by a quiz.

The paper of TalkToEBM shows descriptions and gives no score for them. This suite scores what a description holds: a
second LLM answers questions about the graph from the description only, and the answers come from the model. Two
controls bound the score. With ``nothing``, the reader knows only the name of the feature, so the score shows how much
it guesses. With ``graph text``, the reader has the text that both tools send to the LLM.
"""

import itertools
import os
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import override

import attrs
import numpy as np

from benchmark.comparison.chat_client import PAID_READER, PAID_WRITER, ask, cached_text, run_replies
from benchmark.comparison.datasets import load
from benchmark.comparison.estimates import Estimate
from benchmark.comparison.jobs import run_threads, write_results
from benchmark.comparison.models import fitted
from benchmark.comparison.provenance import DESCRIPTION_SOURCES, GRAPH_SOURCES
from benchmark.comparison.quiz_scores import (
    CANNOT_TELL,
    QuizQuestion,
    Reply,
    Summary,
    difference,
    parse_answer,
    summarize,
)
from benchmark.comparison.replies import blind
from benchmark.comparison.tables import Table, split
from ebaml import DescribeGraphRequest, EBMGraph, ModelOptions, check_token_budget, describe_graph
from ebaml.core.ebm_classes import ExplainableBoostingClassifier

os.environ.setdefault("OPENAI_API_KEY", "unused")

import t2ebm
from t2ebm.llm import AbstractChatModel

GRAPHS: Sequence[tuple[str, str]] = (
    ("diabetes", "Glucose"),
    ("diabetes", "BMI"),
    ("diabetes", "Age"),
    ("compas", "age"),
    ("compas", "priors_count"),
    ("heloc", "ExternalRiskEstimate"),
    ("heloc", "AverageMInFile"),
    ("heloc", "NetFractionRevolvingBurden"),
    ("adult", "age"),
    ("adult", "hours_per_week"),
    ("lending-club", "int_rate"),
    ("lending-club", "dti"),
)
SOURCES = ("nothing", "talktoebm", "ebaml", "graph text")
# what decides each text of EBaMl
MAKERS: Mapping[str, Sequence[Path]] = {
    "ebaml": DESCRIPTION_SOURCES,
    "graph text": GRAPH_SOURCES,
}
REPEATS = 2
# the shares of the people whose value lies below each probe
PROBES = (0.05, 0.35, 0.65, 0.95)
# two probes with scores closer than this share of the range give no question, because a description may skip them
CLEAR_SHARE = 0.1


class _Writer(AbstractChatModel):
    """The writer behind the interface that TalkToEBM asks for."""

    def __init__(self, repeat: int) -> None:
        super().__init__()
        self.repeat = repeat

    @override
    def chat_completion(self, messages: Sequence[Mapping[str, str]], temperature: float, max_tokens: int) -> str:
        """Send the conversation. The client sets the token limit, because the writer thinks before it answers.

        Returns
        -------
        str
            The reply.

        """
        plain = [{"role": message["role"], "content": message["content"]} for message in messages]
        return ask(PAID_WRITER, plain, temperature=temperature, repeat=self.repeat)


def quiz(model: ExplainableBoostingClassifier, training: Table, feature: str) -> list[QuizQuestion]:
    """Make the questions about the graph of a continuous feature.

    Parameters
    ----------
    model: ExplainableBoostingClassifier
        The model.
    training: Table
        The training rows, which place the probes.
    feature: str
        The feature.

    Returns
    -------
    list[QuizQuestion]
        One question for each pair of probes with clearly different scores, and one about the side of the zero line for
        each probe that is clearly away from it.

    """
    position = training.names.index(feature)
    column = training.rows[:, position].astype(float)
    probes = np.unique(np.quantile(column, PROBES, method="nearest"))
    scores = model.term_scores_[position]
    span = float(scores[1:-1].max() - scores[1:-1].min())
    own = scores[np.searchsorted(model.bins_[position][0], probes, side="right") + 1]
    questions = []
    for (first, first_score), (second, second_score) in itertools.combinations(zip(probes, own, strict=True), 2):
        if abs(first_score - second_score) > CLEAR_SHARE * span:
            options = [f"{first:g}", f"{second:g}"]
            questions.append(
                QuizQuestion(
                    f"Which value of {feature} has the higher score in the graph?",
                    options,
                    options[int(second_score > first_score)],
                ),
            )
    for probe, score in zip(probes, own, strict=True):
        if abs(score) > CLEAR_SHARE * span:
            answer = "raises" if score > 0 else "lowers"
            question = (
                f"Does the value {probe:g} of {feature} raise or lower the prediction, compared with a score of 0?"
            )
            questions.append(QuizQuestion(question, ["raises", "lowers"], answer))
    return questions


def _text(source: str, model: ExplainableBoostingClassifier, position: int, repeat: int) -> str:
    match source:
        case "talktoebm":
            return t2ebm.describe_graph(_Writer(repeat), model, position)
        case "ebaml":
            options = ModelOptions.parse(f"openrouter/{PAID_WRITER}")
            return describe_graph(DescribeGraphRequest(model, position, model=options))
        case "graph text":
            return EBMGraph.from_ebm(model, position).to_text(check_budget=check_token_budget)
        case _:
            return "(There is no description of this graph.)"


def _answer(feature: str, text: str, question: QuizQuestion) -> str:
    """Ask the reader one question.

    A reader that gets every question at once tends to answer "cannot tell" to all of them, also when the text gives
    the answers. So each question is a request of its own.

    Returns
    -------
    str
        The option that the reader chose.

    """
    prompt = (
        f"<text>\n{text}\n</text>\n\nThe text describes the graph of the feature {feature} in a model that adds one"
        " score for each feature. A higher score makes the positive outcome of the model more likely. The positive"
        " outcome is not named here on purpose, so knowledge about the world does not help.\n\n<question>\n"
        f"{question.text}\n</question>\n\nAnswer from the text only. The text need not name the values: a range that"
        " holds a value, a trend or a crossing of zero can give the answer. If nothing in the text settles the"
        f' question, answer "{CANNOT_TELL}". Reply with one of these options and nothing else:'
        f" {', '.join([*question.options, CANNOT_TELL])}"
    )
    return parse_answer(ask(PAID_READER, [{"role": "user", "content": blind(prompt)}]), question)


def _reply(job: tuple[str, str, str, int]) -> Reply:
    dataset, feature, source, repeat = job
    data = split(load(dataset))
    model = fitted(dataset, data)
    questions = quiz(model, data.training, feature)
    position = data.training.names.index(feature)
    name = f"description-{dataset}-{feature}-{source.replace(' ', '-')}-{repeat}"
    text = cached_text(
        name,
        lambda: _text(source, model, position, repeat),
        model=PAID_WRITER,
        sources=MAKERS.get(source, ()),
    )
    answers = [_answer(feature, text, question) for question in questions]
    return Reply(
        dataset,
        feature,
        source,
        repeat,
        answers,
        [question.answer for question in questions],
        len(text.split()),
    )


@attrs.frozen
class Results:
    """The summaries, the models, and each reply.

    ``advantage`` is the share of right answers from EBaMl minus that from TalkToEBM, over the same graphs.
    """

    writer: str
    reader: str
    summaries: list[Summary]
    advantage: Estimate | None
    replies: list[Reply]


def run(*, workers: int = 4, progress: bool = True) -> None:
    """Run the suite, and write its results. It costs money, so it needs a plan. A replay needs none.

    Parameters
    ----------
    workers: int
        The number of threads.
    progress: bool
        Whether to show a progress bar.

    """
    warnings.filterwarnings("ignore")
    jobs = [
        (*graph, source, repeat)
        for graph, source, repeat in itertools.product(GRAPHS, SOURCES, range(REPEATS))
        # the two controls send the same text each time
        if repeat == 0 or source in {"talktoebm", "ebaml"}
    ]
    replies = run_threads(_reply, jobs, threads=workers, progress=progress)
    results = Results(
        writer=PAID_WRITER,
        reader=PAID_READER,
        summaries=[summarize(source, replies) for source in SOURCES],
        advantage=difference("ebaml", "talktoebm", replies),
        replies=replies,
    )
    write_results("descriptions", results, replies=run_replies())
