"""Tests of the counterfactuals of a model with pair terms: the status of a plan, the limits and the other plans."""

import attrs
import pytest

from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.core.exceptions import SearchLimitError
from ebaml.local.binary_program import BinaryProgram, ProgramResult
from ebaml.local.covering_backend import ModelStatus, SolveSettings
from ebaml.local.covering_solvers import MipCover
from ebaml.local.fact_types import Counterfactual, LocalOptions
from ebaml.local.minimality import MinimalityStatus
from ebaml.local.ortools_backend import OrToolsBackend
from ebaml.local.pair_counterfactuals import choose_pair_counterfactuals
from ebaml.local.recourse import RecourseOptions
from tests.unit.ebaml.local.conftest import PAIR_INSTANCE, ScriptedPrograms, pair_case


def _plans(
    ebm: ExplainableBoostingClassifier,
    backend: ScriptedPrograms,
    recourse: RecourseOptions | None = None,
) -> list[Counterfactual]:
    options = LocalOptions(
        search=MipCover(backend),
        confidence_level=0,
        min_support=0,
        recourse=recourse or RecourseOptions(),
    )
    case = pair_case(ebm, PAIR_INSTANCE, options)
    return choose_pair_counterfactuals(case.model, case.frame, case.totals, kind=case.kind, options=case.options)


def _without_margin_rows(program: BinaryProgram) -> BinaryProgram:
    """Keep the constraints with two limits: the structure of the layout. The margin rows have one limit.

    Returns
    -------
    BinaryProgram
        The program with no margin row.

    """
    return BinaryProgram(
        program.costs,
        [constraint for constraint in program.constraints if None not in {constraint.lower, constraint.upper}],
    )


def test_a_plan_that_the_solver_proves_cheapest_is_a_solver_proof_with_its_cost_as_the_bound(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    (plan,) = _plans(pair_ebm, ScriptedPrograms())
    assert (plan.minimality, plan.cost, plan.cost_lower_bound) == (MinimalityStatus.SOLVER_PROOF, 1.0, 1.0)
    assert plan.new_decision != 1 or plan.changes


def test_a_plan_at_the_time_limit_is_unproved_with_the_bound_of_the_solver(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    def at_limit(_call: int, program: BinaryProgram) -> ProgramResult:
        solved = OrToolsBackend().solve_program(program, SolveSettings(seed=0))
        return attrs.evolve(solved, status=ModelStatus.FEASIBLE, bound=0.25)

    (plan,) = _plans(pair_ebm, ScriptedPrograms(at_limit))
    assert (plan.minimality, plan.cost, plan.cost_lower_bound) == (MinimalityStatus.UNPROVED, 1.0, 0.25)


def test_the_cost_of_a_plan_is_the_sum_of_its_costs_and_not_the_rounded_objective_of_the_solver(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    # HiGHS on arm64 Linux gives 0.9999999999999999 for a plan with one change
    def rounded(_call: int, program: BinaryProgram) -> ProgramResult:
        solved = OrToolsBackend().solve_program(program, SolveSettings(seed=0))
        return attrs.evolve(solved, objective=0.9999999999999999)

    (plan,) = _plans(pair_ebm, ScriptedPrograms(rounded))
    assert (plan.minimality, plan.cost, plan.cost_lower_bound) == (MinimalityStatus.SOLVER_PROOF, 1.0, 1.0)


def test_a_plan_that_fails_the_strict_check_in_python_is_a_float_near_tie(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    def ignores_the_margin(_call: int, program: BinaryProgram) -> ProgramResult:
        return OrToolsBackend().solve_program(_without_margin_rows(program), SolveSettings(seed=0))

    (plan,) = _plans(pair_ebm, ScriptedPrograms(ignores_the_margin))
    assert plan.minimality is MinimalityStatus.FLOAT_NEAR_TIE


def test_a_search_with_no_plan_and_no_proof_names_the_time_limit_option(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    backend = ScriptedPrograms(lambda _call, _program: ProgramResult(ModelStatus.NO_SOLUTION))
    with pytest.raises(SearchLimitError, match=r"MipCover\(time_limit"):
        _plans(pair_ebm, backend)


def test_no_plan_exists_when_every_feature_is_immutable(pair_ebm: ExplainableBoostingClassifier) -> None:
    assert _plans(pair_ebm, ScriptedPrograms(), RecourseOptions(immutable=("a", "b", "c"))) == []


def test_the_cap_on_the_changes_limits_the_plan(pair_ebm: ExplainableBoostingClassifier) -> None:
    (plan,) = _plans(pair_ebm, ScriptedPrograms(), RecourseOptions(max_changes=1))
    assert len(plan.changes) == 1


def test_each_further_plan_avoids_the_bins_of_the_plans_before(pair_ebm: ExplainableBoostingClassifier) -> None:
    plans = _plans(pair_ebm, ScriptedPrograms(), RecourseOptions(plans=3))
    moves = [{(change.feature, change.to_bin) for change in plan.changes} for plan in plans]
    assert len(plans) >= 2
    assert all(not first & second for index, first in enumerate(moves) for second in moves[index + 1 :])
    assert [plan.cost for plan in plans] == sorted(plan.cost for plan in plans)
