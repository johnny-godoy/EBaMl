"""Tests of the quiz that scores the description of a graph."""

import pytest
from benchmark.comparison.quiz_scores import QuizQuestion, Reply, difference, parse_answer, summarize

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


def _reply(feature: str, source: str, right: int, repeat: int = 0) -> Reply:
    answers = ["raises"] * right + ["lowers"] * (4 - right)
    return Reply("d", feature, source, repeat, answers, ["raises"] * 4, 10)


def test_two_texts_of_one_graph_count_as_one_graph() -> None:
    """The suite counted 24 texts of 12 graphs as 24 independent samples, so its intervals were too narrow."""
    replies = [_reply("f", "ebaml", 4), _reply("f", "ebaml", 2, repeat=1), _reply("g", "ebaml", 1)]
    summary = summarize("ebaml", replies)
    assert summary.correct is not None
    assert (summary.texts, summary.graphs, summary.correct.count) == (3, 2, 2)
    assert summary.correct.mean == pytest.approx((0.75 + 0.25) / 2)


def test_the_difference_pairs_the_texts_of_the_same_graph() -> None:
    replies = [
        _reply("g", "talktoebm", 1),
        _reply("f", "ebaml", 4),
        _reply("g", "ebaml", 2),
        _reply("f", "talktoebm", 3),
    ]
    found = difference("ebaml", "talktoebm", replies)
    assert found is not None
    assert (found.mean, found.low, found.high) == pytest.approx((0.25, 0.25, 0.25))
