"""Tests of the quiz that scores the description of a graph."""

import pytest
from benchmark.comparison.quiz_scores import QuizQuestion, Reply, parse_answer, summarize

QUESTION = QuizQuestion("Which value has the higher score?", ["5.41", "14.55"], "5.41")


@pytest.mark.parametrize(
    ("reply", "answer"),
    [("5.41", "5.41"), ("The text says so.\n**14.55**", "14.55"), ("Cannot tell.", "cannot tell"), ("{", ""), ("", "")],
)
def test_the_option_of_a_reply_is_found(reply: str, answer: str) -> None:
    assert parse_answer(reply, QUESTION) == answer


def test_an_unreadable_reply_is_not_a_wrong_answer() -> None:
    reply = Reply("d", "f", "ebaml", 0, ["5.41", "", "14.55"], ["5.41"] * 3, 10)
    summary = summarize("ebaml", [reply])
    assert summary.correct is not None
    assert summary.wrong is not None
    assert summary.correct.mean == pytest.approx(1 / 3)
    assert (summary.wrong.mean, summary.unreadable) == (pytest.approx(1 / 3), 1)
