"""The values of the features and the cells of the pair terms of an EBM, for the local explanations.

An EBM with pair terms adds a score for each pair of values of two features to the scores of the main effects. A pair
term cuts a continuous feature at its own points, so the main effect and a pair term of one feature can have different
bins. The *atoms* of a feature are the finest bins: the intervals between the cut points of the main effect and of every
pair term of the feature. A category is an atom. An atom lies in one bin of the main effect and in one bin of each pair
term, so the model has one score for each atom of each feature and each pair of atoms.

``PairwiseModel`` holds the atoms and the tables of the pair terms. A ``MarginTerms`` holds the numbers of one margin of
the decision: the signed score and the deviation of each bin of each term. The searches of
``ebaml.local.pair_programs`` read the margin of an assignment of an atom to each feature from these numbers.
"""

import typing

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.core import kernels
from ebaml.core.custom_types import ExplainableBoostingModel, FeatureType
from ebaml.core.exceptions import UnsupportedModelError
from ebaml.graphs.feature_bins import feature_bins
from ebaml.graphs.model_structure import Pairwise
from ebaml.graphs.pair_graph import PairAxis, PairGraph
from ebaml.local.fact_features import Feature, bin_label


@attrs.frozen
class Atoms:
    """The finest bins of one feature.

    Attributes
    ----------
    main_bins: npt.NDArray[np.intp]
        The bin of the main effect that each atom lies in.
    labels: list[str]
        The text of each atom: its interval, or its category.
    instance: int
        The atom of the value of the instance.

    """

    main_bins: npt.NDArray[np.intp]
    labels: list[str]
    instance: int


@attrs.frozen
class Cell:
    """The row and the column of a cell of a pair term."""

    row: int
    column: int


@attrs.frozen
class MarginCells:
    """The score and the standard deviation of each cell of a pair term, as one margin sees them."""

    scores: npt.NDArray[np.float64]
    stds: npt.NDArray[np.float64]


@attrs.frozen
class OutputScores:
    """The score of each output of the model for one assignment, and the standard deviation of each score."""

    scores: list[float]
    stds: list[float]


@attrs.frozen
class _BuiltAtoms:
    """The atoms of a feature, and for each pair axis of the feature the bin that each atom lies in."""

    atoms: Atoms
    axis_bins: list[npt.NDArray[np.intp]]


@attrs.frozen
class PairTable:
    """The scores of one pair term, and the bin of each atom of its two features.

    Attributes
    ----------
    name: str
        The name of the term, as ``interpret`` writes it: ``"a & b"``.
    first, second: int
        The positions of the two features, in the order of the term.
    first_bins, second_bins: npt.NDArray[np.intp]
        For each atom of the feature, the row or the column of the table that the atom lies in.
    scores: npt.NDArray[np.float64]
        The score of each cell, with one row for each bin of the first feature, one column for each bin of the second,
        and one score for each output of the model on the last axis.
    stds: npt.NDArray[np.float64]
        The standard deviation of each score, in the shape of ``scores``.

    """

    name: str
    first: int
    second: int
    first_bins: npt.NDArray[np.intp]
    second_bins: npt.NDArray[np.intp]
    scores: npt.NDArray[np.float64]
    stds: npt.NDArray[np.float64]

    def view(self, columns: tuple[int, int] | None) -> MarginCells:
        """Read the table as one margin sees it.

        Parameters
        ----------
        columns: tuple[int, int] | None
            The winner and the rival of a margin of a model with several outputs, else ``None``.

        Returns
        -------
        MarginCells
            The score and the deviation of each cell. A margin of two outputs has the difference of the scores and the
            sum of the deviations (kernel K6, as ``Feature.against`` reads a main effect).

        """
        if columns is None:
            return MarginCells(self.scores[..., 0], self.stds[..., 0])
        shape = self.scores.shape[:2]
        outputs = self.scores.shape[2]
        view = kernels.margin_view(self.scores.reshape(-1, outputs), self.stds.reshape(-1, outputs), columns)
        return MarginCells(view.scores.reshape(shape), view.deviations.reshape(shape))

    def cell(self, assignment: list[int]) -> Cell:
        """Find the cell of the pair term for an assignment of an atom to each feature.

        Parameters
        ----------
        assignment: list[int]
            The atom of each feature.

        Returns
        -------
        Cell
            The row and the column.

        """
        return Cell(int(self.first_bins[assignment[self.first]]), int(self.second_bins[assignment[self.second]]))


@attrs.frozen
class Shifts:
    """How far a score moves, in deviations, for a term of an assignment.

    A term that holds the same bin or cell as the instance is *kept*, and any other term is *changed*.

    Attributes
    ----------
    changed: float
        The number of deviations to add to the score of a changed term.
    kept: float
        The number of deviations to add to the score of a kept term.

    """

    changed: float
    kept: float


@attrs.frozen
class MarginTerms:
    """The numbers of one margin: ``offset`` plus the signed term of each bin of each term.

    Attributes
    ----------
    offset: float
        The part of the margin that no feature changes: the signed intercept, minus the signed threshold.
    main: list[npt.NDArray[np.float64]]
        For each feature, the signed score of each bin of its main effect.
    main_stds: list[npt.NDArray[np.float64]]
        The deviation of each score of ``main``.
    cells: list[npt.NDArray[np.float64]]
        For each pair term, the signed score of each cell.
    cell_stds: list[npt.NDArray[np.float64]]
        The deviation of each score of ``cells``.

    """

    offset: float
    main: list[npt.NDArray[np.float64]]
    main_stds: list[npt.NDArray[np.float64]]
    cells: list[npt.NDArray[np.float64]]
    cell_stds: list[npt.NDArray[np.float64]]


@attrs.frozen
class PairwiseModel:
    """The features of an instance, their atoms and the tables of the pair terms.

    Attributes
    ----------
    features: list[Feature]
        The main effect of each feature, with the bin of the instance and the bins that the search may use.
    atoms: list[Atoms]
        The atoms of each feature.
    tables: list[PairTable]
        The pair terms with a score other than zero.
    intercepts: list[float]
        The intercept of each output of the model.

    """

    features: list[Feature]
    atoms: list[Atoms]
    tables: list[PairTable]
    intercepts: list[float]

    @property
    def instance(self) -> list[int]:
        """The atom of the instance for each feature."""
        return [atoms.instance for atoms in self.atoms]

    def reachable(self, feature_index: int) -> npt.NDArray[np.bool_]:
        """Mark the atoms that a counterfactual may use: the atoms in a reachable bin, and the atom of the instance.

        Parameters
        ----------
        feature_index: int
            The position of the feature.

        Returns
        -------
        npt.NDArray[np.bool_]
            For each atom, whether it is reachable.

        """
        atoms = self.atoms[feature_index]
        marks = self.features[feature_index].reachable[atoms.main_bins].copy()
        marks[atoms.instance] = True
        return marks

    def plausible(self, feature_index: int) -> npt.NDArray[np.bool_]:
        """Mark the atoms in a bin with enough training support, and the atom of the instance.

        Parameters
        ----------
        feature_index: int
            The position of the feature.

        Returns
        -------
        npt.NDArray[np.bool_]
            For each atom, whether it is plausible.

        """
        atoms = self.atoms[feature_index]
        marks = self.features[feature_index].plausible[atoms.main_bins].copy()
        marks[atoms.instance] = True
        return marks

    def terms(self, offset: float, sign: int, columns: tuple[int, int] | None) -> MarginTerms:
        """Write the numbers of one margin.

        Parameters
        ----------
        offset: float
            The intercept of the margin minus its threshold, before the sign.
        sign: int
            ``1`` if the margin says that the score is high, ``-1`` otherwise.
        columns: tuple[int, int] | None
            The two outputs that the margin compares, or ``None``.

        Returns
        -------
        MarginTerms
            The signed terms.

        """
        views = [feature.against(columns) for feature in self.features]
        cells = [table.view(columns) for table in self.tables]
        return MarginTerms(
            offset=sign * offset,
            main=[sign * view.scores for view in views],
            main_stds=[view.stds for view in views],
            cells=[sign * view.scores for view in cells],
            cell_stds=[view.stds for view in cells],
        )

    def margin(
        self,
        terms: MarginTerms,
        assignment: list[int],
        shifts: Shifts,
    ) -> float:
        """Add up the margin of an assignment of an atom to each feature.

        The score of each term moves as ``shifts`` says.

        Parameters
        ----------
        terms: MarginTerms
            The numbers of the margin.
        assignment: list[int]
            The atom of each feature.
        shifts: Shifts
            The movement of the score of a changed term and of a kept term.

        Returns
        -------
        float
            The margin.

        """
        instance = self.instance
        total = terms.offset
        for index, atoms in enumerate(self.atoms):
            bin_index = int(atoms.main_bins[assignment[index]])
            kept = bin_index == int(atoms.main_bins[instance[index]])
            shift = shifts.kept if kept else shifts.changed
            total += float(terms.main[index][bin_index] + shift * terms.main_stds[index][bin_index])
        for position, table in enumerate(self.tables):
            cell = table.cell(assignment)
            shift = shifts.kept if cell == table.cell(instance) else shifts.changed
            total += float(
                terms.cells[position][cell.row, cell.column] + shift * terms.cell_stds[position][cell.row, cell.column],
            )
        return total

    def output_scores(self, assignment: list[int]) -> OutputScores:
        """Add up the score of each output of the model for an assignment, with its standard deviation.

        Parameters
        ----------
        assignment: list[int]
            The atom of each feature.

        Returns
        -------
        OutputScores
            The score of each output, from the intercepts and the fitted scores of the terms, and the deviation of each
            score, as the root of the sum of the squares of the deviations of the terms.

        """
        scores = np.array(self.intercepts, dtype=float)
        variances = np.zeros_like(scores)
        for feature, atoms, atom in zip(self.features, self.atoms, assignment, strict=True):
            bin_index = int(atoms.main_bins[atom])
            scores += feature.outputs(bin_index)
            variances += feature.output_stds(bin_index) ** 2
        for table in self.tables:
            cell = table.cell(assignment)
            scores += table.scores[cell.row, cell.column]
            variances += table.stds[cell.row, cell.column] ** 2
        return OutputScores(scores.tolist(), np.sqrt(variances).tolist())


def _cuts(axis: PairAxis) -> npt.NDArray[np.float64]:
    """Read the cut points of a continuous axis: the upper end of each bin but the last.

    Returns
    -------
    npt.NDArray[np.float64]
        The cut points, in increasing order.

    """
    return np.array([float(bin_range[1]) for bin_range in axis.x_vals[:-1]], dtype=float)


def _continuous_atoms(
    ebm: ExplainableBoostingModel,
    feature: Feature,
    index: int,
    axes: list[PairAxis],
) -> _BuiltAtoms:
    """Cut a continuous feature at the cut points of its main effect and of each of its pair terms.

    Returns
    -------
    _BuiltAtoms
        The atoms, and for each axis the bin that each atom lies in.

    """
    main_axis = PairAxis(
        feature.name,
        FeatureType.CONTINUOUS,
        feature_bins(ebm, index, term_size=1, use_feature_bounds=False),
    )
    cuts = np.unique(np.concatenate([_cuts(main_axis), *(_cuts(axis) for axis in axes)]))
    lower = np.concatenate([[-np.inf], cuts])
    upper = np.concatenate([cuts, [np.inf]])
    low_end, high_end = (float(bound) for bound in ebm.feature_bounds_[index])
    labels = [
        bin_label((max(float(low), low_end), min(float(high), high_end)))
        for low, high in zip(lower, upper, strict=True)
    ]
    instance = int(np.searchsorted(cuts, float(typing.cast(typing.SupportsFloat | str, feature.value)), side="right"))
    bins = [np.searchsorted(_cuts(axis), lower, side="right") for axis in axes]
    main_bins = np.searchsorted(_cuts(main_axis), lower, side="right")
    return _BuiltAtoms(
        Atoms(main_bins.astype(np.intp), labels, instance),
        [bin_row.astype(np.intp) for bin_row in bins],
    )


def _nominal_atoms(feature: Feature, axes: list[PairAxis]) -> _BuiltAtoms:
    """Take each category of a nominal feature as an atom.

    Returns
    -------
    _BuiltAtoms
        The atoms, and for each axis the bin that each atom lies in.

    Raises
    ------
    UnsupportedModelError
        If a pair term lacks a category of the main effect.

    """
    categories = [str(category) for category in feature.graph.x_vals]
    bins = []
    for axis in axes:
        positions = {str(category): position for position, category in enumerate(axis.x_vals)}
        missing = [category for category in categories if category not in positions]
        if missing:
            msg = f"The pair term of {feature.name!r} has no bin for the categories {missing}."
            raise UnsupportedModelError(msg)
        bins.append(np.array([positions[category] for category in categories], dtype=np.intp))
    return _BuiltAtoms(Atoms(np.arange(len(categories), dtype=np.intp), categories, feature.bin_index), bins)


def read_pairwise(
    ebm: ExplainableBoostingModel,
    structure: Pairwise,
    features: list[Feature],
) -> PairwiseModel:
    """Read the atoms and the pair tables of a model with pair terms.

    Parameters
    ----------
    ebm: ExplainableBoostingModel
        The fitted EBM.
    structure: Pairwise
        The structure of the model: the pair terms with a score other than zero.
    features: list[Feature]
        The main effect of each feature, as ``read_main_effects`` reads it.

    Returns
    -------
    PairwiseModel
        The model.

    """
    graphs = [PairGraph.from_ebm(ebm, name, use_feature_bounds=False) for name in structure.pair_terms]
    term_names = list(ebm.term_names_)
    positions = [list(ebm.term_features_[term_names.index(name)]) for name in structure.pair_terms]
    atoms: list[Atoms] = []
    atom_bins: dict[tuple[int, int], npt.NDArray[np.intp]] = {}
    for index, feature in enumerate(features):
        users = [
            (table, side) for table, pair in enumerate(positions) for side, member in enumerate(pair) if member == index
        ]
        axes = [graphs[table].row if side == 0 else graphs[table].column for table, side in users]
        if feature.graph.feature_type is FeatureType.CONTINUOUS:
            built = _continuous_atoms(ebm, feature, index, axes)
        else:
            built = _nominal_atoms(feature, axes)
        atoms.append(built.atoms)
        atom_bins.update(zip(users, built.axis_bins, strict=True))
    tables = [
        PairTable(
            graph.term_name,
            pair[0],
            pair[1],
            atom_bins[table, 0],
            atom_bins[table, 1],
            _outputs(graph.scores),
            _outputs(graph.stds),
        )
        for table, (graph, pair) in enumerate(zip(graphs, positions, strict=True))
    ]
    intercepts = np.ravel(ebm.intercept_).tolist()
    return PairwiseModel(features, atoms, tables, intercepts)


def _outputs(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Give a table one score for each output on its last axis.

    Returns
    -------
    npt.NDArray[np.float64]
        The table, with a last axis of one score for a model with one output.

    """
    return values[..., np.newaxis] if values.ndim == 2 else values  # ruff: ignore[magic-value-comparison] -- a table has rows and columns, and a third axis for the classes
