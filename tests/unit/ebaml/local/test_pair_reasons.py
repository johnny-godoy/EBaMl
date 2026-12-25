"""Tests of the sufficient reason of a model with pair terms: the cuts of the search and each way that it can end."""

import itertools

import pytest

from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.core.exceptions import SearchLimitError
from ebaml.local import pair_elimination
from ebaml.local import pair_reasons as pair_reasons_module
from ebaml.local.binary_program import BinaryProgram, ProgramResult
from ebaml.local.covering_backend import ModelStatus
from ebaml.local.covering_solvers import MipCover
from ebaml.local.fact_types import LocalOptions, SufficientReason
from ebaml.local.minimality import MinimalityStatus
from ebaml.local.pair_model import Shifts
from ebaml.local.pair_reasons import find_pair_reason, worst_completion
from ebaml.local.pair_search import pair_search
from tests.unit.ebaml.local.conftest import PAIR_INSTANCE, ScriptedPrograms, pair_case


# Tell the master program, whose costs are 0 or 1, from a worst-case program, whose costs are scores.
def _is_master(program: BinaryProgram) -> bool:
    return set(program.costs) <= {0.0, 1.0}


def _reason(
    ebm: ExplainableBoostingClassifier,
    backend: ScriptedPrograms | None = None,
    confidence_level: float = 0.0,
) -> SufficientReason | None:
    options = LocalOptions(
        search=MipCover(backend or ScriptedPrograms()),
        confidence_level=confidence_level,
        min_support=0,
    )
    case = pair_case(ebm, PAIR_INSTANCE, options)
    return find_pair_reason(case.model, case.frame.side.margins, case.totals, options)


def test_the_reason_fixes_the_features_that_keep_the_decision_and_the_solver_proves_it_smallest(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    reason = _reason(pair_ebm)
    assert reason is not None
    assert reason.minimality is MinimalityStatus.SOLVER_PROOF
    assert reason.guaranteed_margin > 0
    assert reason.lower_bound == len(reason.features)


def test_a_decision_that_the_confidence_does_not_support_has_no_reason(pair_ebm: ExplainableBoostingClassifier) -> None:
    assert _reason(pair_ebm, confidence_level=0.999999999) is None


def test_the_worst_completion_of_a_fixed_instance_is_the_instance_and_a_free_one_is_lower(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    case = pair_case(pair_ebm, PAIR_INSTANCE)
    margin = case.frame.side.margins[0]
    terms = case.model.terms(margin.offset(case.model.intercepts), margin.sign, margin.columns)
    search = pair_search(case.options.search, 0)
    feature_count = len(case.model.features)
    everyone = set(range(feature_count))
    fixed = worst_completion(case.model, terms, everyone, search, 0.0)
    free = worst_completion(case.model, terms, set(), search, 0.0)
    assert fixed.assignment == case.model.instance
    assert fixed.value == pytest.approx(case.model.margin(terms, case.model.instance, Shifts(0.0, 0.0)))
    assert free.value <= fixed.value
    assert free.value == pytest.approx(case.model.margin(terms, free.assignment, Shifts(0.0, 0.0)))


def test_a_worst_case_search_with_no_completion_names_the_time_limit_option(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    backend = ScriptedPrograms(lambda _call, _program: ProgramResult(ModelStatus.NO_SOLUTION))
    with pytest.raises(SearchLimitError, match=r"MipCover\(time_limit"):
        _reason(pair_ebm, backend)


def test_a_master_program_with_no_solution_names_the_time_limit_option(pair_ebm: ExplainableBoostingClassifier) -> None:
    backend = ScriptedPrograms(
        lambda _call, program: ProgramResult(ModelStatus.NO_SOLUTION) if _is_master(program) else None,
    )
    with pytest.raises(SearchLimitError, match="master program"):
        _reason(pair_ebm, backend)


def test_a_master_program_with_no_feasible_set_fixes_every_feature_and_claims_no_proof(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    backend = ScriptedPrograms(
        lambda _call, program: ProgramResult(ModelStatus.INFEASIBLE) if _is_master(program) else None,
    )
    reason = _reason(pair_ebm, backend)
    assert reason is not None
    assert reason.features == ["a", "b", "c"]
    assert (reason.minimality, reason.lower_bound) == (MinimalityStatus.FLOAT_NEAR_TIE, 0)


def test_a_reason_at_the_time_limit_is_unproved(pair_ebm: ExplainableBoostingClassifier) -> None:
    def at_limit(_call: int, program: BinaryProgram) -> ProgramResult | None:
        if not _is_master(program):
            return None
        return ProgramResult(ModelStatus.FEASIBLE, [0, 1, 2], 3.0, 0.0)

    reason = _reason(pair_ebm, ScriptedPrograms(at_limit))
    assert reason is not None
    assert reason.minimality is MinimalityStatus.UNPROVED


@pytest.mark.parametrize("deviation_weight", [0.0, 1.5])
def test_the_solver_finds_the_worst_margin_of_the_elimination_for_every_set_of_fixed_features(
    pair_ebm: ExplainableBoostingClassifier,
    monkeypatch: pytest.MonkeyPatch,
    deviation_weight: float,
) -> None:
    case = pair_case(pair_ebm, PAIR_INSTANCE)
    margin = case.frame.side.margins[0]
    terms = case.model.terms(margin.offset(case.model.intercepts), margin.sign, margin.columns)
    backend = ScriptedPrograms()
    search = pair_search(MipCover(backend), 0)
    sets = [{index for index, bit in enumerate(bits) if bit} for bits in itertools.product((0, 1), repeat=3)]
    eliminated = [worst_completion(case.model, terms, fixed, search, deviation_weight) for fixed in sets]
    monkeypatch.setattr(pair_elimination, "LARGEST_TABLE", 0)
    solved = [worst_completion(case.model, terms, fixed, search, deviation_weight) for fixed in sets]
    assert [item.value for item in eliminated] == pytest.approx([item.value for item in solved])
    assert all(item.proved for item in [*eliminated, *solved])


def test_a_worst_case_program_with_no_solution_names_the_time_limit_option(
    pair_ebm: ExplainableBoostingClassifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # a model whose elimination is too large asks the solver
    monkeypatch.setattr(pair_elimination, "LARGEST_TABLE", 0)
    backend = ScriptedPrograms(
        lambda _call, program: None if _is_master(program) else ProgramResult(ModelStatus.NO_SOLUTION),
    )
    with pytest.raises(SearchLimitError, match="no completion"):
        _reason(pair_ebm, backend)


def test_a_search_that_does_not_end_in_the_rounds_it_may_run_names_the_limit(
    pair_ebm: ExplainableBoostingClassifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pair_reasons_module, "_MAX_ROUNDS", 0)
    with pytest.raises(SearchLimitError, match="did not end in 0 rounds"):
        _reason(pair_ebm)
