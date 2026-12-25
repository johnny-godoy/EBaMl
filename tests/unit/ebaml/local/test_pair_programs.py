"""Tests of the integer programs of a model with pair terms: the layout, the margin as an expression and the pruning."""

import numpy as np
import pytest

from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.local.binary_program import LinearConstraint
from ebaml.local.covering_backend import ModelStatus, SolveSettings
from ebaml.local.ortools_backend import OrToolsBackend
from ebaml.local.pair_model import PairwiseModel, Shifts
from ebaml.local.pair_programs import Layout, atom_coefficients, margin_sum, undominated_atoms
from tests.unit.ebaml.local.conftest import PAIR_INSTANCE, pair_case


def _full_layout(ebm: ExplainableBoostingClassifier) -> Layout:
    model = pair_case(ebm, PAIR_INSTANCE).model
    return Layout.build(model, [np.arange(len(atoms.labels), dtype=np.intp) for atoms in model.atoms])


def _picked(layout: Layout, assignment: list[int]) -> list[int]:
    cells = [table.cell(assignment) for table in layout.model.tables]
    return [
        *(variables[atom] for variables, atom in zip(layout.atom_variables, assignment, strict=True)),
        *(variables[cell.row, cell.column] for variables, cell in zip(layout.cell_variables, cells, strict=True)),
    ]


@pytest.mark.parametrize(("changed", "kept"), [(0.0, 0.0), (1.5, 0.0), (0.0, -0.7), (-2.0, 1.0)])
def test_the_expression_of_a_margin_equals_the_margin_of_every_assignment(
    pair_ebm: ExplainableBoostingClassifier,
    changed: float,
    kept: float,
) -> None:
    case = pair_case(pair_ebm, PAIR_INSTANCE)
    layout = _full_layout(pair_ebm)
    margin = case.frame.side.margins[0]
    terms = case.model.terms(margin.offset(case.model.intercepts), margin.sign, margin.columns)
    shifts = Shifts(changed, kept)
    expression = layout.expression(terms, shifts)
    rng = np.random.default_rng(0)
    sizes = [len(atoms.labels) for atoms in case.model.atoms]
    assignments = [case.model.instance, *([int(rng.integers(size)) for size in sizes] for _ in range(25))]
    for assignment in assignments:
        coefficient_of = dict(zip(expression.indices, expression.coefficients, strict=True))
        total = expression.constant + sum(coefficient_of[variable] for variable in _picked(layout, assignment))
        assert total == pytest.approx(case.model.margin(terms, assignment, shifts))
        # the domains hold every atom, so an atom is its own position
        summed = margin_sum(case.model, terms, layout.domains, shifts)
        assert summed.total(assignment) == pytest.approx(case.model.margin(terms, assignment, shifts))


def test_a_solution_of_the_structure_is_an_assignment_with_the_cells_of_its_atoms(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    layout = _full_layout(pair_ebm)
    rng = np.random.default_rng(1)
    for _ in range(10):
        costs = {variable: float(rng.normal()) for variable in range(layout.variable_count)}
        result = OrToolsBackend().solve_program(layout.program(costs, []), SolveSettings(seed=0))
        assert result.status is ModelStatus.OPTIMAL
        assignment = layout.assignment(result.picked)
        assert sorted(result.picked) == sorted(_picked(layout, assignment))


def test_the_extra_constraints_and_the_costs_enter_the_program(pair_ebm: ExplainableBoostingClassifier) -> None:
    layout = _full_layout(pair_ebm)
    extra = LinearConstraint([0], [1.0], lower=1.0)
    program = layout.program({0: 2.5}, [extra])
    assert program.costs[0] == pytest.approx(2.5)
    assert sum(program.costs) == pytest.approx(2.5)
    assert len(program.costs) == layout.variable_count
    assert program.constraints == [*layout.constraints, extra]


def test_the_coefficient_of_an_atom_is_the_kept_term_in_the_bin_of_the_instance_and_the_changed_term_elsewhere(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    case = pair_case(pair_ebm, PAIR_INSTANCE)
    model = case.model
    margin = case.frame.side.margins[0]
    terms = model.terms(margin.offset(model.intercepts), margin.sign, margin.columns)
    for index, atoms in enumerate(model.atoms):
        every = np.arange(len(atoms.labels), dtype=np.intp)
        values = atom_coefficients(model, terms, index, every, Shifts(3.0, -1.0))
        for atom in every:
            bin_index = int(atoms.main_bins[atom])
            shift = -1.0 if bin_index == int(atoms.main_bins[atoms.instance]) else 3.0
            assert values[atom] == pytest.approx(
                terms.main[index][bin_index] + shift * terms.main_stds[index][bin_index],
            )

    # Name the bin of each pair term of the feature that holds the atom.


def _signature(model: PairwiseModel, feature_index: int, atom: int) -> tuple[int, ...]:
    return tuple(
        int(table.first_bins[atom] if table.first == feature_index else table.second_bins[atom])
        for table in model.tables
        if feature_index in {table.first, table.second}
    )


# one and two columns take one sort, and three columns take the loop
@pytest.mark.parametrize("columns", [1, 2, 3])
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("feature_index", [0, 1, 2])
def test_an_atom_stays_unless_another_atom_of_its_pair_bins_is_no_worse_and_earlier_or_better(
    pair_ebm: ExplainableBoostingClassifier,
    columns: int,
    seed: int,
    feature_index: int,
) -> None:
    model = pair_case(pair_ebm, PAIR_INSTANCE).model
    atoms = np.arange(len(model.atoms[feature_index].labels), dtype=np.intp)
    atom_numbers = atoms.tolist()
    # small whole numbers make equal and tied atoms common
    vectors = np.random.default_rng(seed).integers(0, 3, size=(len(atoms), columns)).astype(float)
    expected = [
        atom
        for atom in atom_numbers
        if not any(
            _signature(model, feature_index, other) == _signature(model, feature_index, atom)
            and np.all(vectors[other] <= vectors[atom])
            and (np.any(vectors[other] < vectors[atom]) or other < atom)
            for other in atom_numbers
        )
    ]
    assert undominated_atoms(model, feature_index, atoms, vectors).tolist() == expected
