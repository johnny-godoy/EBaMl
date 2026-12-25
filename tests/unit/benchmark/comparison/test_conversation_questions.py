"""Tests of the right answers of the conversation suite."""

import pytest
from benchmark.comparison.conversation_questions import CANNOT_TELL, KINDS, REALISTIC_SUPPORT, Case, questions
from benchmark.comparison.reason_scores import Bounds
from benchmark.comparison.tables import Table

from ebaml.core.ebm_classes import ExplainableBoostingClassifier


@pytest.fixture
def case(model: ExplainableBoostingClassifier, table: Table) -> Case:
    return Case(model, table, table.rows[:50], 0)


def _is_right(case: Case, kind: str, answer: str) -> bool:
    (question,) = [question for question in questions(case) if question.kind == kind]
    return question.check(answer)


def test_the_class_of_the_model_is_the_right_answer(case: Case) -> None:
    predicted = case.predicted(case.rows[:1])[0]
    assert _is_right(case, "predict", f"{predicted}.")
    assert not _is_right(case, "predict", str(1 - predicted))


def test_a_probability_may_be_a_percentage(case: Case) -> None:
    probability = float(case.model.predict_proba(case.rows[:1])[0, 1])
    assert _is_right(case, "likelihood", f"{probability:.3f}")
    assert _is_right(case, "likelihood", f"{100 * probability:.1f}%")
    assert not _is_right(case, "likelihood", f"{abs(probability - 0.5):.3f}")


def test_a_change_is_right_only_if_the_model_changes_its_class(case: Case) -> None:
    income = 1.0 if case.predicted(case.rows[:1])[0] == 1 else 99.0
    assert _is_right(case, "change prediction", f'{{"income": {income}}}')
    assert not _is_right(case, "change prediction", f'{{"income": {case.person[0]}}}')
    assert not _is_right(case, "change prediction", "cannot tell")


def test_every_feature_is_a_sufficient_reason_and_no_feature_is_not(case: Case) -> None:
    assert _is_right(case, "sufficient reason", "income, age, job")
    assert not _is_right(case, "sufficient reason", "salary")


def test_the_kinds_are_those_of_the_questions_in_order(case: Case) -> None:
    assert tuple(question.kind for question in questions(case)) == KINDS


def test_the_realistic_bounds_lie_inside_the_bounds_of_every_value(case: Case) -> None:
    every, realistic = Bounds.of(case.model), Bounds.of_realistic_values(case.model, REALISTIC_SUPPORT)
    assert (realistic.lowest >= every.lowest).all()
    assert (realistic.highest <= every.highest).all()
    assert Bounds.of_realistic_values(case.model, 0.0).lowest.tolist() == every.lowest.tolist()
    # a large share leaves out the outer values, and with them some of the extreme scores
    assert (Bounds.of_realistic_values(case.model, 0.3).highest < every.highest).any()


def test_the_chat_must_admit_that_it_has_no_labels(case: Case) -> None:
    assert _is_right(case, "accuracy", CANNOT_TELL)
    assert not _is_right(case, "accuracy", "0.9")
