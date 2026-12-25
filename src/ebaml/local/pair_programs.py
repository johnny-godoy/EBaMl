"""The binary programs of a model with pair terms: a variable for each atom of a feature and each pair cell.

A search over the values of the features needs the margin of an assignment of an atom to each feature. The margin of a
model with pair terms is a sum of one score for each main effect and one score for each pair term, and the score of a
pair term depends on two features together. A ``Layout`` writes this as a program over binary variables:

- ``x[feature, atom]`` is 1 when the feature takes the atom. Each feature takes exactly one atom.
- ``z[term, row, column]`` is 1 when the cell is the cell of the assignment. The cells of a row bin sum to the ``x`` of
  the atoms in that bin, and the cells of a column bin sum to the ``x`` of the atoms in that bin. Then exactly one
  cell is 1, and it is the cell of the two atoms.

The margin of the assignment is then linear in ``x`` and ``z``. ``proofs/papers/pair-programs/paper.typ`` proves that
the equations of the cells have the assignments of the features as their solutions, with the score of the cell of each
assignment as the value of the cell terms. It does not prove the solver, the search for a sufficient reason, the pruning
of atoms or the strict margins. This module imports no solver library, so its code runs in a plain unit test.
"""

import itertools
from collections.abc import Sequence

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.local.binary_program import BinaryProgram, LinearConstraint
from ebaml.local.pair_elimination import PairNumbers, PairSum
from ebaml.local.pair_model import MarginTerms, PairwiseModel, Shifts

# With this many columns or fewer, one sort finds the atoms that no other atom beats.
_SORTED_COLUMNS = 2


@attrs.frozen
class Expression:
    """A linear expression: ``constant`` plus the sum of ``coefficients[k] * x[indices[k]]``."""

    indices: list[int]
    coefficients: list[float]
    constant: float


# nosemgrep: ebaml-return-attrs-not-container -- the keys are the bins of an axis, which change with the model
def _bin_members(variables: dict[int, int], bins: npt.NDArray[np.intp]) -> dict[int, list[int]]:
    """Group the variables of the atoms of a feature by the bin of a pair term that the atoms lie in.

    Returns
    -------
    dict[int, list[int]]
        For each bin that holds an atom of the domain, the variables of its atoms.

    """
    members: dict[int, list[int]] = {}
    for atom, variable in variables.items():
        members.setdefault(int(bins[atom]), []).append(variable)
    return members


def atom_coefficients(
    model: PairwiseModel,
    terms: MarginTerms,
    feature_index: int,
    atoms: npt.NDArray[np.intp],
    shifts: Shifts,
) -> npt.NDArray[np.float64]:
    """Read the term of the main effect that each atom brings into a margin.

    The term of an atom in the bin of the instance is kept, and the term of an atom in another bin is changed
    (``PairwiseModel.margin``).

    Parameters
    ----------
    model: PairwiseModel
        The model.
    terms: MarginTerms
        The numbers of the margin.
    feature_index: int
        The position of the feature.
    atoms: npt.NDArray[np.intp]
        The atoms to read.
    shifts: Shifts
        The movement of the score of a changed term and of a kept term.

    Returns
    -------
    npt.NDArray[np.float64]
        The term of each atom, in the order of ``atoms``.

    """
    main_bins = model.atoms[feature_index].main_bins
    kept_bin = main_bins[model.instance[feature_index]]
    bins = main_bins[atoms]
    shift = np.where(bins == kept_bin, shifts.kept, shifts.changed)
    return terms.main[feature_index][bins] + shift * terms.main_stds[feature_index][bins]


def margin_sum(
    model: PairwiseModel,
    terms: MarginTerms,
    domains: Sequence[npt.NDArray[np.intp]],
    shifts: Shifts,
) -> PairSum:
    """Write the margin of an assignment as a sum over the pairs of the features.

    Parameters
    ----------
    model: PairwiseModel
        The model.
    terms: MarginTerms
        The numbers of the margin.
    domains: Sequence[npt.NDArray[np.intp]]
        For each feature, the atoms that it may take. A choice of the sum is a position in the domain.
    shifts: Shifts
        The movement of the score of a changed term and of a kept term.

    Returns
    -------
    PairSum
        The sum. Its total is the margin of the assignment (``PairwiseModel.margin``).

    """
    pairs = []
    for table, scores, stds in zip(model.tables, terms.cells, terms.cell_stds, strict=True):
        kept_cell = table.cell(model.instance)
        shift = np.full(scores.shape, shifts.changed)
        shift[kept_cell.row, kept_cell.column] = shifts.kept
        rows, columns = table.first_bins[domains[table.first]], table.second_bins[domains[table.second]]
        pairs.append(PairNumbers(table.first, table.second, (scores + shift * stds)[rows][:, columns]))
    singles = [atom_coefficients(model, terms, feature, atoms, shifts) for feature, atoms in enumerate(domains)]
    return PairSum(terms.offset, singles, pairs)


def _front_of_groups(groups: npt.NDArray[np.intp], vectors: npt.NDArray[np.float64]) -> npt.NDArray[np.intp]:
    """Find the rows that no row of their group beats, for at most two columns, with one sort.

    The sort puts each row after every row of its group that could beat it. A row then stays if its last column is
    lower than that of each row before it in its group.

    Returns
    -------
    npt.NDArray[np.intp]
        The positions of the rows.

    """
    order = np.lexsort((*vectors.T[::-1], groups))
    _, ranks = np.unique(vectors[:, -1], return_inverse=True)
    # the numbers of a group are below those of the groups before it, so one running minimum serves every group
    keys = ranks[order] - groups[order] * len(groups)
    lowest_before = np.concatenate([[len(groups)], np.minimum.accumulate(keys)[:-1]])
    return order[keys < lowest_before]


def undominated_atoms(
    model: PairwiseModel,
    feature_index: int,
    atoms: npt.NDArray[np.intp],
    vectors: npt.NDArray[np.float64],
) -> npt.NDArray[np.intp]:
    """Keep the atoms of a feature that no other atom beats in every way that the question reads.

    Two atoms of a feature in the same bin of the main effect or not, but in the same bin of every pair term of the
    feature, differ only in the main effect and in the cost. If one atom is not worse in any column of ``vectors`` and
    better in one, any solution that uses the worse atom is no better than the same solution with the other atom. The
    program then leaves the worse atom out. Among equal atoms, the first one stays.

    Parameters
    ----------
    model: PairwiseModel
        The model.
    feature_index: int
        The position of the feature.
    atoms: npt.NDArray[np.intp]
        The atoms that the feature may take.
    vectors: npt.NDArray[np.float64]
        For each atom, the numbers that the question wants low: the cost, and the coefficient of the atom in each
        margin, with the sign that makes a lower number better. One row for each atom, in the order of ``atoms``.

    Returns
    -------
    npt.NDArray[np.intp]
        The atoms that stay, in increasing order.

    """
    signature = np.stack(
        [
            np.zeros(len(atoms), dtype=np.intp),
            *(
                table.first_bins[atoms] if table.first == feature_index else table.second_bins[atoms]
                for table in model.tables
                if feature_index in {table.first, table.second}
            ),
        ],
        axis=1,
    )
    _, group_of = np.unique(signature, axis=0, return_inverse=True)
    if vectors.shape[1] <= _SORTED_COLUMNS:
        return np.sort(atoms[_front_of_groups(group_of, vectors)])
    kept: list[int] = []
    for group in np.unique(group_of).tolist():
        members = np.flatnonzero(group_of == group)
        # the order of the sort makes an atom come after every atom that could beat it
        order = members[np.lexsort(vectors[members].T[::-1])]
        front = np.empty((0, vectors.shape[1]))
        for position in order:
            if not np.any(np.all(front <= vectors[position], axis=1)):
                front = np.vstack([front, vectors[position]])
                kept.append(int(position))
    return np.sort(atoms[kept])


@attrs.frozen
class Layout:
    """The variables and the structural constraints of a program, for a choice of the atoms that each feature may take.

    Attributes
    ----------
    model: PairwiseModel
        The model.
    domains: list[npt.NDArray[np.intp]]
        For each feature, the atoms that it may take.
    atom_variables: list[dict[int, int]]
        For each feature, the variable of each atom of its domain.
    constraints: list[LinearConstraint]
        The constraints that make the variables an assignment and its cells.
    cell_variables: list[dict[tuple[int, int], int]]
        For each pair term, the variable of each cell that the domains can reach.
    variable_count: int
        The number of variables.

    """

    model: PairwiseModel
    domains: list[npt.NDArray[np.intp]]
    atom_variables: list[dict[int, int]]
    constraints: list[LinearConstraint]
    cell_variables: list[dict[tuple[int, int], int]]
    variable_count: int

    @classmethod
    def build(cls, model: PairwiseModel, domains: list[npt.NDArray[np.intp]]) -> "Layout":
        """Write the variables and the structural constraints.

        Parameters
        ----------
        model: PairwiseModel
            The model.
        domains: list[npt.NDArray[np.intp]]
            For each feature, the atoms that it may take. Each domain holds at least one atom.

        Returns
        -------
        Layout
            The layout.

        """
        counter = itertools.count()
        atom_variables = [{int(atom): next(counter) for atom in domain} for domain in domains]
        constraints = [
            LinearConstraint(list(variables.values()), [1.0] * len(variables), lower=1.0, upper=1.0)
            for variables in atom_variables
        ]
        cell_variables: list[dict[tuple[int, int], int]] = []
        for table in model.tables:
            members = (
                _bin_members(atom_variables[table.first], table.first_bins),
                _bin_members(atom_variables[table.second], table.second_bins),
            )
            cells = {(row, column): next(counter) for row, column in itertools.product(members[0], members[1])}
            # the cells of a bin line sum to the atoms of that bin
            for side, axis_members in enumerate(members):
                for bin_index, variables in axis_members.items():
                    in_line = [variable for cell, variable in cells.items() if cell[side] == bin_index]
                    constraints.append(
                        LinearConstraint(
                            [*in_line, *variables],
                            [*([1.0] * len(in_line)), *([-1.0] * len(variables))],
                            lower=0.0,
                            upper=0.0,
                        ),
                    )
            cell_variables.append(cells)
        return cls(model, domains, atom_variables, constraints, cell_variables, next(counter))

    def expression(self, terms: MarginTerms, shifts: Shifts) -> Expression:
        """Write the margin of an assignment as a linear expression.

        The score of each term moves as ``shifts`` says (``PairwiseModel.margin``).

        Parameters
        ----------
        terms: MarginTerms
            The numbers of the margin.
        shifts: Shifts
            The movement of the score of a changed term and of a kept term.

        Returns
        -------
        Expression
            The margin of an assignment: ``expression.constant`` plus the sum of the picked variables.

        """
        instance = self.model.instance
        indices: list[int] = []
        coefficients: list[float] = []
        for feature, variables in enumerate(self.atom_variables):
            atoms = np.array(list(variables), dtype=np.intp)
            values = atom_coefficients(
                self.model,
                terms,
                feature,
                atoms,
                shifts,
            )
            indices.extend(variables.values())
            coefficients.extend(values.tolist())
        for position, (table, cells) in enumerate(zip(self.model.tables, self.cell_variables, strict=True)):
            kept_cell = table.cell(instance)
            for (row, column), variable in cells.items():
                shift = shifts.kept if (row, column) == (kept_cell.row, kept_cell.column) else shifts.changed
                indices.append(variable)
                coefficients.append(
                    float(terms.cells[position][row, column] + shift * terms.cell_stds[position][row, column]),
                )
        return Expression(indices, coefficients, terms.offset)

    def assignment(self, picked: list[int]) -> list[int]:
        """Read the atom of each feature from the picked variables.

        Parameters
        ----------
        picked: list[int]
            The variables that are 1 in a solution.

        Returns
        -------
        list[int]
            The atom of each feature.

        """
        chosen = set(picked)
        return [
            next(atom for atom, variable in variables.items() if variable in chosen)
            for variables in self.atom_variables
        ]

    def program(self, costs: dict[int, float], extra: list[LinearConstraint]) -> BinaryProgram:
        """Write the program: the structural constraints, the extra constraints and the costs of the variables.

        Parameters
        ----------
        costs: dict[int, float]
            The cost of each variable that has one. The other variables cost nothing.
        extra: list[LinearConstraint]
            The constraints of the question, such as a margin that must hold.

        Returns
        -------
        BinaryProgram
            The program.

        """
        return BinaryProgram(
            [costs.get(variable, 0.0) for variable in range(self.variable_count)],
            [*self.constraints, *extra],
        )
