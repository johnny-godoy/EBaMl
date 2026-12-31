"""The questions about a graph, and the scores of the reader who answers them from a text.

The module imports no compared tool, so the unit tests run without the group ``comparison``.
"""

import itertools
from collections.abc import Callable, Sequence

import attrs
import numpy as np

from benchmark.comparison.estimates import Estimate, estimate, paired_difference

CANNOT_TELL = "cannot tell"


@attrs.frozen
class QuizQuestion:
    """A question about a graph, with the answer that the model gives."""

    text: str
    options: list[str]
    answer: str


@attrs.frozen
class Reply:
    """The answers of the reader for one text of one graph."""

    dataset: str
    feature: str
    source: str
    repeat: int
    answers: list[str]
    keys: list[str]
    words: int


def parse_answer(reply: str, question: QuizQuestion) -> str:
    """Find the option that a reply names.

    Parameters
    ----------
    reply: str
        The reply of the reader.
    question: QuizQuestion
        The question.

    Returns
    -------
    str
        The option, or an empty text if the last line of the reply is no option.

    """
    last_line = reply.strip().splitlines()[-1].strip(" .*`\"'") if reply.strip() else ""
    return next((option for option in [*question.options, CANNOT_TELL] if option == last_line.lower()), "")


@attrs.frozen
class Summary:
    """The score of the reader with the texts of one source.

    Attributes
    ----------
    source: str
        The source of the text.
    texts: int
        The number of texts.
    graphs: int
        The number of graphs. Two texts of one graph are no independent sample, so the intervals count the graphs.
    questions: int
        The number of questions.
    correct: Estimate | None
        The mean share of right answers of a graph, over its texts. The interval resamples the graphs.
    wrong: Estimate | None
        The same for the wrong answers, without the answers "cannot tell" and the unreadable ones.
    unreadable: int
        The replies that name no option.
    words: float
        The mean number of words of a text.

    """

    source: str
    texts: int
    graphs: int
    questions: int
    correct: Estimate | None
    wrong: Estimate | None
    unreadable: int
    words: float


def _right(reply: Reply) -> float:
    return float(np.mean([answer == key for answer, key in zip(reply.answers, reply.keys, strict=True)]))


def _wrong(reply: Reply) -> float:
    pairs = zip(reply.answers, reply.keys, strict=True)
    return float(np.mean([answer not in {key, CANNOT_TELL, ""} for answer, key in pairs]))


def _graph(reply: Reply) -> tuple[str, str]:
    return reply.dataset, reply.feature


def _by_graph(replies: Sequence[Reply], score: Callable[[Reply], float]) -> list[float]:
    """Average the texts of each graph.

    Returns
    -------
    list[float]
        One mean for each graph, in the order of the names of the graphs.

    """
    groups = itertools.groupby(sorted(replies, key=_graph), key=_graph)
    return [float(np.mean([score(reply) for reply in group])) for _, group in groups]


def difference(first: str, second: str, replies: Sequence[Reply]) -> Estimate | None:
    """Compare the right answers from the texts of two sources, graph by graph.

    Parameters
    ----------
    first: str
        A key of ``SOURCES``.
    second: str
        Another key of ``SOURCES``, with texts of the same graphs.
    replies: Sequence[Reply]
        Every reply.

    Returns
    -------
    Estimate | None
        The share of ``first`` minus the share of ``second``.

    """
    return paired_difference(
        *(_by_graph([reply for reply in replies if reply.source == source], _right) for source in (first, second)),
    )


def summarize(source: str, replies: Sequence[Reply]) -> Summary:
    """Score the replies for the texts of one source.

    Parameters
    ----------
    source: str
        A key of ``SOURCES``.
    replies: Sequence[Reply]
        Every reply.

    Returns
    -------
    Summary
        The score.

    """
    own = [reply for reply in replies if reply.source == source]
    return Summary(
        source=source,
        texts=len(own),
        graphs=len({_graph(reply) for reply in own}),
        questions=sum(len(reply.keys) for reply in own),
        correct=estimate(_by_graph(own, _right)),
        wrong=estimate(_by_graph(own, _wrong)),
        unreadable=sum(not answer for reply in own for answer in reply.answers),
        words=float(np.mean([reply.words for reply in own])),
    )
