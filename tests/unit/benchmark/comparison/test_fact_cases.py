"""Tests of the cases of the experiment on computed facts."""

import attrs
import pytest
from benchmark.comparison import fact_cases
from benchmark.comparison.cases import Part
from benchmark.comparison.fact_cases import GROUPS, Case, Group, Problem, choose_cases
from benchmark.comparison.replies import JSON, Row

NAMES = ["age", "income", "debt"]


def _cases(
    problem: Problem,
    monkeypatch: pytest.MonkeyPatch,
    group: Group,
    count: int = 5,
    part: Part = Part.DEVELOPMENT,
) -> list[Case]:
    made = attrs.evolve(group, problem=lambda: (problem, problem.training.rows))
    monkeypatch.setattr(fact_cases, "GROUPS", {"group": made})
    return choose_cases("group", count, part=part, seen=())


def _plan(case: Case) -> dict[str, JSON]:
    # the income and the debt that the model likes best
    return {"income": 9.0, "debt": 0.0} if case.problem.predict(case.row) == "0" else {"income": 0.0, "debt": 9.0}


def test_a_plan_is_valid_only_if_the_model_changes_its_class(
    problem: Problem,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (case, *_) = _cases(problem, monkeypatch, Group(GROUPS["several-changes"].problem))
    assert case.judge({"changes": _plan(case)})["valid"] == 1
    unchanged: dict[str, JSON] = {"income": case.problem.instance(case.row)["income"]}
    nothing: dict[str, JSON] = {}
    unknown: dict[str, JSON] = {"height": 3.0}
    for changes in (unchanged, nothing, unknown, None):
        assert case.judge({"changes": changes})["valid"] == 0


def test_a_plan_that_changes_a_locked_feature_is_not_valid(
    problem: Problem,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (case, *_) = _cases(problem, monkeypatch, Group(GROUPS["several-changes"].problem))
    locked = attrs.evolve(case, locked=("income",))
    assert locked.judge({"changes": _plan(case)})["valid"] == 0


def test_the_locked_group_locks_the_features_of_the_best_plan(
    problem: Problem,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for case in _cases(problem, monkeypatch, GROUPS["locked-features"]):
        free_plan = problem.facts(case.row).counterfactuals[0]
        assert {"age", *(change.feature for change in free_plan.changes)} == set(case.locked)


def test_a_reason_needs_every_feature_that_it_names(problem: Problem, monkeypatch: pytest.MonkeyPatch) -> None:
    cases = _cases(problem, monkeypatch, GROUPS["sufficient-reason"], count=40)
    case = next(case for case in cases if case.fewest < len(NAMES))
    reason = problem.facts(case.row).sufficient_reason
    assert reason is not None
    assert case.judge({"features": [*reason.features]}) == {"valid": 1, "fewest": 1, "sufficient": 1}
    assert case.judge({"features": [*NAMES]}) == {"valid": 0, "fewest": 0, "sufficient": 1}
    assert case.judge({"features": ["height"]})["valid"] == 0


def test_the_group_near_zero_has_both_classes(problem: Problem, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fact_cases, "NEAR_ZERO", 20.0)
    cases = _cases(problem, monkeypatch, GROUPS["margin-near-zero"], count=6)
    assert {problem.predict(case.row) for case in cases} == {"0", "1"}


def test_a_row_whose_class_the_text_hides_is_no_case(problem: Problem, monkeypatch: pytest.MonkeyPatch) -> None:
    hidden = {str(row) for row in problem.training.rows[::2]}

    def misread(own: Problem, row: Row) -> str:
        return "neither" if str(row) in hidden else own.predict(row)

    monkeypatch.setattr(Problem, "class_in_text", misread)
    cases = _cases(problem, monkeypatch, GROUPS["sufficient-reason"], count=20)
    assert not {str(case.row) for case in cases} & hidden


def test_the_class_in_the_text_is_the_class_of_the_model_for_short_graphs(problem: Problem) -> None:
    rows = problem.training.rows[:100]
    assert [problem.class_in_text(row) for row in rows] == [problem.predict(row) for row in rows]
