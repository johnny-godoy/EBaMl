"""Tests of the scores of a recourse plan."""

import attrs
import numpy as np
import pytest
from benchmark.comparison.recourse_scores import Answer, Judge, MethodRun, Plan, Row, Ruler, summarize

from ebaml.core.ebm_classes import ExplainableBoostingClassifier

RULER = Ruler(["income", "age", "job"], {"income": 10.0, "age": 5.0})
REJECTED: Row = np.array([10.0, 40.0, "clerk"], dtype=object)
ACCEPTED: Row = np.array([90.0, 40.0, "clerk"], dtype=object)


def _plan(distance: float, *, valid: bool = True, breaks_limits: bool = False) -> Plan:
    return Plan(valid=valid, distance=distance, changed=1, refit_share=1.0, breaks_limits=breaks_limits)


def _run(method: str, *answers: list[Plan]) -> MethodRun:
    return MethodRun("d", "s", method, [Answer(person, plans, None, 1.0, "") for person, plans in enumerate(answers)])


def test_the_distance_scales_a_number_and_counts_a_category_as_one() -> None:
    assert RULER.distance(REJECTED, np.array([30.0, 45.0, "pilot"], dtype=object)) == pytest.approx(2 + 1 + 1)


def test_the_judge_asks_the_model_whether_a_plan_is_valid(model: ExplainableBoostingClassifier) -> None:
    judge = Judge(model, [model], RULER, ["age"])
    answer = judge.judge(0, REJECTED, lambda _person: [ACCEPTED, REJECTED])
    assert [plan.valid for plan in answer.plans] == [True, False]
    assert [plan.changed for plan in answer.plans] == [1, 0]
    assert [plan.refit_share for plan in answer.plans] == [1.0, 0.0]
    assert answer.diversity == pytest.approx(8.0)


def test_a_plan_that_changes_an_immutable_feature_breaks_the_limits(model: ExplainableBoostingClassifier) -> None:
    older = np.array([90.0, 41.0, "clerk"], dtype=object)
    assert Judge(model, [], RULER, ["age"]).score(REJECTED, older).breaks_limits


def test_an_exception_of_a_method_is_a_failure_with_its_name(model: ExplainableBoostingClassifier) -> None:
    def fail(_person: Row) -> list[Row]:
        raise TimeoutError

    answer = Judge(model, [], RULER, []).judge(0, REJECTED, fail)
    assert (answer.plans, answer.error) == ([], "TimeoutError")


def test_the_excess_compares_with_the_shortest_plan_of_any_method() -> None:
    first, second = _run("first", [_plan(1.0)], [_plan(4.0)]), _run("second", [_plan(1.5)], [_plan(2.0)])
    summary = summarize(first, [first, second])
    assert summary.excess is not None
    assert summary.excess.mean == pytest.approx((0.0 + 1.0) / 2)
    assert summary.shortest == 1


def test_an_invalid_plan_neither_solves_a_person_nor_sets_the_shortest_distance() -> None:
    good, bad = _run("good", [_plan(3.0)]), _run("bad", [_plan(1.0, valid=False), _plan(1.0, breaks_limits=True)])
    assert summarize(good, [good, bad]).shortest == 1
    summary = summarize(bad, [good, bad])
    assert (summary.solved, summary.invalid, summary.distance) == (0, 2, None)


def test_two_plans_tie_if_they_differ_only_by_the_value_inside_a_bin() -> None:
    first, second = _run("first", [_plan(1.0)]), _run("second", [_plan(1.005)])
    assert summarize(second, [first, second]).shortest == 1


def test_a_plan_that_no_refitted_model_checks_has_no_refit_share(model: ExplainableBoostingClassifier) -> None:
    run = MethodRun("d", "s", "m", [Judge(model, [], RULER, []).judge(0, REJECTED, lambda _person: [ACCEPTED])])
    assert run.answers[0].plans[0].refit_share is None
    assert summarize(run, [run]).refit_share is None


def test_the_judge_finds_a_move_to_a_code_of_a_missing_record(model: ExplainableBoostingClassifier) -> None:
    """A code that the person already has is no move, and a category is never a code."""
    judge = Judge(model, [], RULER, [], missing_below=20.0)
    assert judge.score(ACCEPTED, REJECTED).to_missing
    assert not judge.score(REJECTED, np.array([10.0, 45.0, "pilot"], dtype=object)).to_missing
    assert not Judge(model, [], RULER, []).score(ACCEPTED, REJECTED).to_missing
    to_code = attrs.evolve(_plan(1.0), to_missing=True)
    run = _run("m", [to_code, to_code], [_plan(1.0)])
    assert summarize(run, [run]).to_missing == 1
