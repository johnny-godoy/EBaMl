"""The questions about a graph, and the scores of the reader who answers them from a text.

The module imports no compared tool, so the unit tests run without the group ``comparison``.
"""

from collections.abc import Sequence

import attrs
import numpy as np

from benchmark.comparison.estimates import Estimate, estimate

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
    questions: int
        The number of questions.
    correct: Estimate | None
        The mean share of right answers of a text. The interval resamples the texts.
    wrong: Estimate | None
        The mean share of wrong answers, without the answers "cannot tell" and the unreadable ones.
    unreadable: int
        The replies that name no option.
    words: float
        The mean number of words of a text.

    """

    source: str
    texts: int
    questions: int
    correct: Estimate | None
    wrong: Estimate | None
    unreadable: int
    words: float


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
    pairs = [list(zip(reply.answers, reply.keys, strict=True)) for reply in own]
    return Summary(
        source=source,
        texts=len(own),
        questions=sum(len(reply.keys) for reply in own),
        correct=estimate([float(np.mean([answer == key for answer, key in text])) for text in pairs]),
        wrong=estimate([
            float(np.mean([answer not in {key, CANNOT_TELL, ""} for answer, key in text])) for text in pairs
        ]),
        unreadable=sum(not answer for reply in own for answer in reply.answers),
        words=float(np.mean([reply.words for reply in own])),
    )
