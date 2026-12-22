"""Tests of the binary programs and the protocol of the backends that solve them."""

from ebaml.local.binary_program import BinaryProgram, LinearConstraint, ProgramBackend, ProgramResult
from ebaml.local.covering_backend import ModelStatus
from ebaml.local.ortools_backend import OrToolsBackend


def test_a_constraint_has_no_limit_unless_it_is_given() -> None:
    constraint = LinearConstraint([0], [1.0])
    assert (constraint.lower, constraint.upper) == (None, None)


def test_a_result_with_no_solution_has_no_pick_cost_or_bound() -> None:
    result = ProgramResult(ModelStatus.NO_SOLUTION)
    assert (result.picked, result.objective, result.bound) == ([], None, None)


def test_the_or_tools_backend_solves_programs_and_a_plain_object_does_not() -> None:
    assert isinstance(OrToolsBackend(), ProgramBackend)
    assert not isinstance(object(), ProgramBackend)


def test_a_program_holds_its_costs_and_constraints() -> None:
    constraint = LinearConstraint([0, 1], [1.0, 1.0], lower=1.0)
    program = BinaryProgram([1.0, 2.0], [constraint])
    assert (program.costs, program.constraints) == ([1.0, 2.0], [constraint])
