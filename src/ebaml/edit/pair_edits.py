"""The edits of a pair term.

A pair term has a score for each cell, which is a pair of a bin of the row feature and a bin of the column feature. An
edit selects the rows and the columns with the same selections as a main effect (``Bins``, ``Categories``,
``ValueInterval``, ``WholeGraph``), and it changes the cells where a selected row meets a selected column. A rectangle
is a ``Bins`` of the rows and a ``Bins`` of the columns, a row is one bin of the rows and ``WholeGraph`` of the columns,
and a column is the other way round.

Each edit follows the rules of ``edits``: no edit re-centres the term, a score that a person sets has no fitted
uncertainty, and a multiclass classifier takes ``class_label``. ``PurifyPairTerm`` is the only edit that changes more
than one term.
"""

from collections.abc import Callable, Sequence
from typing import cast, override

import attrs
import numpy as np
import numpy.typing as npt
from interpret.utils import purify  # pyrefly: ignore[implicit-reexport] -- interpret.utils lists purify only through a noqa import

from ebaml.core.custom_types import ClassLabel, ExplainableBoostingModel, FeatureType
from ebaml.core.exceptions import EditError
from ebaml.edit import model_write
from ebaml.edit.bin_edits import SplitBin
from ebaml.edit.edits import Edit, EditOutcome
from ebaml.edit.model_view import TermView, class_text, class_views, term_view
from ebaml.edit.pair_view import PairView, pair_view
from ebaml.edit.selections import Selection, WholeGraph


def _number(value: float) -> str:
    return format(value, ".4g")


def _class_suffix(views: Sequence[PairView]) -> str:
    return " for each class" if len(views) > 1 else class_text(views[0].class_label)


@attrs.frozen(eq=False)
class _CellTarget:
    """The pair term of an edit in one class column, and the cells that the edit changes."""

    view: PairView
    row_positions: tuple[int, ...]
    column_positions: tuple[int, ...]

    @property
    def scores(self) -> npt.NDArray[np.float64]:
        """The scores of the selected cells, one row for each selected row and one column for each selected column."""
        return self.view.scores[np.ix_(list(self.row_positions), list(self.column_positions))]

    def write(self, ebm: ExplainableBoostingModel, values: npt.ArrayLike) -> None:
        """Set the scores of the selected cells in the column of the view."""
        model_write.set_cell_scores(
            ebm,
            model_write.CellBlock(
                self.view.term,
                self.row_positions,
                self.column_positions,
                self.view.column,
            ),
            values,
        )


@attrs.frozen(eq=False)
class _CellTargets:
    """The selected cells of an edit, in each class column that the edit changes."""

    columns: tuple[_CellTarget, ...]

    @property
    def view(self) -> PairView:
        """The view of the first column, which has the axes of every column."""
        return self.columns[0].view

    @property
    def row_positions(self) -> tuple[int, ...]:
        """The positions of the selected rows, which are the same in every column."""
        return self.columns[0].row_positions

    @property
    def column_positions(self) -> tuple[int, ...]:
        """The positions of the selected columns, which are the same in every column."""
        return self.columns[0].column_positions

    def write_each(self, ebm: ExplainableBoostingModel, new_scores: Callable[[_CellTarget], npt.ArrayLike]) -> None:
        """Set the selected scores of each class column to the scores that a function gives for that column."""
        for column in self.columns:
            column.write(ebm, new_scores(column))

    def describe(self) -> str:
        """Describe the selected cells and the classes for the text of an edit.

        Returns
        -------
        str
            For example ``12 cells of age & income (age 18 to 40, income 0 to 50)``.

        """
        text = self.view.describe_cells(self.row_positions, self.column_positions)
        return text + _class_suffix([column.view for column in self.columns])


def _views(ebm: ExplainableBoostingModel, term: str, class_label: ClassLabel | None) -> tuple[PairView, ...]:
    model_write.check_editable(ebm)
    return class_views(pair_view(ebm, term), class_label)


def _resolve_cells(
    ebm: ExplainableBoostingModel,
    term: str,
    rows: Selection,
    columns: Selection,
    class_label: ClassLabel | None,
) -> _CellTargets:
    views = _views(ebm, term, class_label)
    row_positions = rows.resolve(views[0].rows)
    column_positions = columns.resolve(views[0].columns)
    return _CellTargets(tuple(_CellTarget(view, row_positions, column_positions) for view in views))


@attrs.frozen
class ShiftCells(Edit):
    """Add one value to each selected cell of a pair term. GAM Changer has no pair terms, so it has no such tool."""

    term: str
    rows: Selection
    columns: Selection = attrs.field(factory=WholeGraph)
    delta: float = 0.0
    class_label: ClassLabel | None = None

    @override
    def run(self, ebm: ExplainableBoostingModel) -> EditOutcome:
        target = _resolve_cells(ebm, self.term, self.rows, self.columns, self.class_label)
        target.write_each(ebm, lambda column: column.scores + self.delta)
        text = f"Add {_number(self.delta)} to the scores of {target.describe()}"
        return EditOutcome(
            None,
            (),
            text,
            pair_term=self.term,
            row_positions=target.row_positions,
            column_positions=target.column_positions,
        )


@attrs.frozen
class SetCells(Edit):
    """Set each selected cell of a pair term to one value. Use it to flatten a region or to make a cell neutral."""

    term: str
    rows: Selection
    columns: Selection = attrs.field(factory=WholeGraph)
    value: float = 0.0
    class_label: ClassLabel | None = None

    @override
    def run(self, ebm: ExplainableBoostingModel) -> EditOutcome:
        target = _resolve_cells(ebm, self.term, self.rows, self.columns, self.class_label)
        text = f"Set {target.describe()} to {_number(self.value)}"
        target.write_each(ebm, lambda _: self.value)
        return EditOutcome(
            None,
            (),
            text,
            pair_term=self.term,
            row_positions=target.row_positions,
            column_positions=target.column_positions,
        )


# nosemgrep: ebaml-return-attrs-not-container -- the positions of the rows and of the columns, a homogeneous pair
def _all_positions(view: PairView) -> tuple[tuple[int, ...], tuple[int, ...]]:
    rows, columns = view.all_scores.shape[:2]
    return tuple(range(rows)), tuple(range(columns))


@attrs.frozen
class ScalePairTerm(Edit):
    """Multiply every score of a pair term by a factor. The intercept and the main effects stay."""

    term: str
    factor: float
    class_label: ClassLabel | None = None

    @override
    def run(self, ebm: ExplainableBoostingModel) -> EditOutcome:
        views = _views(ebm, self.term, self.class_label)
        for view in views:
            model_write.scale_term(ebm, view.term, self.factor, column=view.column)
        text = f"Multiply the scores of {self.term}{_class_suffix(views)} by {_number(self.factor)}"
        rows, columns = _all_positions(views[0])
        return EditOutcome(None, (), text, pair_term=self.term, row_positions=rows, column_positions=columns)


@attrs.frozen
class ZeroPairTerm(Edit):
    """Set every score of a pair term to 0, the missing bins and the unseen bins too. The term stays in the model.

    Use it for "the model must not use this pair of features together". ``RemoveTerms`` removes the term instead. A
    pair term whose scores are all 0 changes no prediction, and ``model_structure`` names it as a zero pair term.
    """

    term: str
    class_label: ClassLabel | None = None

    @override
    def run(self, ebm: ExplainableBoostingModel) -> EditOutcome:
        views = _views(ebm, self.term, self.class_label)
        rows, columns = _all_positions(views[0])
        for view in views:
            model_write.set_cell_scores(ebm, model_write.CellBlock(view.term, rows, columns, view.column), 0.0)
        text = f"Set every score of {self.term}{_class_suffix(views)} to 0"
        return EditOutcome(None, (), text, pair_term=self.term, row_positions=rows, column_positions=columns)


# the result of ``interpret.utils.purify``: the purified scores, the impurity of each axis, and the intercept
type _Purified = tuple[
    npt.NDArray[np.float64],
    list[tuple[tuple[int, ...], npt.NDArray[np.float64]]],
    npt.NDArray[np.float64],
]


def _inner_cuts(axis: TermView) -> list[float]:
    return [left for left, _ in axis.bin_edges()[1:]]


def _split_main_effect_at_pair_cuts(ebm: ExplainableBoostingModel, pair_axis: TermView) -> None:
    """Split the bins of a main effect at each cut that the pair term has and the main effect lacks.

    A split keeps the score of the bin, so no prediction changes. The main effect can then hold the step function of
    the pair term exactly.
    """
    if pair_axis.feature_type is not FeatureType.CONTINUOUS:
        return
    for cut in _inner_cuts(pair_axis):
        main = term_view(ebm, pair_axis.feature_name)
        edges = main.bin_edges()
        low, high = edges[0][0], edges[-1][1]
        if low < cut < high and cut not in _inner_cuts(main):
            SplitBin(pair_axis.feature_name, cut).run(ebm)


def _main_effect_gain(
    main: TermView,
    pair_axis: TermView,
    impurity: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Give the score that the pair term adds to each bin of the main effect.

    The pair term reads the bins of its own axis. A bin of the main effect lies inside one of them, because the main
    effect has every cut of the axis. The gain of the main effect bin is the impurity of that axis bin.

    Returns
    -------
    npt.NDArray[np.float64]
        One row for each row of the main effect, with the shape of ``impurity`` after the first axis.

    """
    if main.feature_type is FeatureType.CONTINUOUS:
        middles = [(left + right) / 2 for left, right in main.bin_edges()]
        inside = pair_axis.positions_of(middles)
    else:
        inside = pair_axis.positions_of(main.categories())
    positions = [0, *inside.tolist(), pair_axis.unseen_position]
    return impurity[positions]


@attrs.frozen
class PurifyPairTerm(Edit):
    """Move the means of the rows and of the columns of a pair term into the main effects of its two features.

    The pair term then has a weighted mean of 0 in each row and in each column, so each main effect holds the whole
    effect of its feature alone (Lengerich et al., AISTATS 2020, arXiv:1911.04974). The sum of the main effects, the
    pair term and the intercept does not change, so no prediction changes, except by rounding. The weights are the
    training weights of the cells.

    The pair term and the main effect may have different cuts. The edit first splits each bin of the main effect at
    the cuts of the pair term, as ``SplitBin`` does, so that the main effect holds the move exactly. The standard
    deviations of the bins stay. Nothing purifies a model by itself: this edit is the only place.
    """

    term: str

    @override
    def run(self, ebm: ExplainableBoostingModel) -> EditOutcome:
        view = pair_view(ebm, self.term)
        model_write.check_editable(ebm)
        weights = view.weights
        if weights.sum() <= 0:
            msg = f"No cell of {self.term!r} has training weight, so the pair term cannot be purified."
            raise EditError(msg)
        scores = view.all_scores
        pure, impurities, intercept = cast(_Purified, purify(scores, weights))
        gains = dict(impurities)
        for axis_number, axis in enumerate((view.rows, view.columns)):
            _split_main_effect_at_pair_cuts(ebm, axis)
            main = term_view(ebm, axis.feature_name)
            gain = _main_effect_gain(main, axis, gains[axis_number,])
            model_write.add_to_scores(ebm, main.term, gain)
        model_write.add_to_scores(ebm, view.term, pure - scores)
        model_write.add_to_intercept(ebm, intercept)
        text = (
            f"Purify {self.term}: move the means of its rows and columns into the main effects of"
            f" {view.rows.feature_name} and {view.columns.feature_name}"
        )
        rows, columns = _all_positions(view)
        return EditOutcome(None, (), text, pair_term=self.term, row_positions=rows, column_positions=columns)
