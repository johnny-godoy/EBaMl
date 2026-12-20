"""The pair term of two features, seen as a table of cells that an edit addresses.

The scores of a pair term have one row for each bin of the first feature and one column for each bin of the second
feature. Each axis has a missing bin first and an unseen bin last, as the term of a main effect does. A *position* is an
index along one axis of ``term_scores_``, so the cell of a row position and a column position is one score. Each axis is
a ``TermView``, so the selections of a main effect (``Bins``, ``Categories``, ``ValueInterval``) resolve the rows and
the columns of a pair term.

A multiclass classifier has one score for each class in each cell, in the last axis of ``term_scores_``. A view of one
class reads one score in each cell.
"""

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.core.custom_types import ClassLabel, ExplainableBoostingModel, normalize_feature_type
from ebaml.core.exceptions import SelectionError
from ebaml.edit.model_view import TermView
from ebaml.graphs.model_structure import model_structure

_PAIR_SIZE = 2


@attrs.frozen(eq=False)
class PairView:
    """The pair term of two features in one EBM.

    The view reads the model on demand, so it shows the scores that the model holds when you read them. ``rows`` and
    ``columns`` are the views of the two axes. ``column`` is the class whose scores the view reads in a multiclass
    model, and ``class_label`` names that class. Both are ``None`` for a view of every score.
    """

    ebm: ExplainableBoostingModel
    term: int
    term_name: str
    rows: TermView
    columns: TermView
    column: int | None = None
    class_label: ClassLabel | None = None

    @property
    def all_scores(self) -> npt.NDArray[np.float64]:
        """The scores of every cell, with one entry for each class of a multiclass model in the last axis."""
        return np.asarray(self.ebm.term_scores_[self.term], dtype=float)

    @property
    def scores(self) -> npt.NDArray[np.float64]:
        """The scores of every cell in the class of the view, the missing bins first and the unseen bins last."""
        scores = self.all_scores
        return scores if self.column is None else scores[..., self.column]

    @property
    def weights(self) -> npt.NDArray[np.float64]:
        """The training weight of every cell of the term."""
        return np.asarray(self.ebm.bin_weights_[self.term], dtype=float)

    def cell_label(self, row_position: int, column_position: int) -> str:
        """Name one cell, as the report shows it.

        Parameters
        ----------
        row_position : int
            The position along the rows.
        column_position : int
            The position along the columns.

        Returns
        -------
        str
            The bin of the row feature and the bin of the column feature, for example ``age 18 to 40, income missing``.

        """
        return (
            f"{self.rows.feature_name} {self.rows.label(row_position)},"
            f" {self.columns.feature_name} {self.columns.label(column_position)}"
        )

    def describe_cells(self, row_positions: tuple[int, ...], column_positions: tuple[int, ...]) -> str:
        """Describe a block of cells for the text of an edit.

        Parameters
        ----------
        row_positions : tuple[int, ...]
            The positions along the rows, in increasing order.
        column_positions : tuple[int, ...]
            The positions along the columns, in increasing order.

        Returns
        -------
        str
            For example ``12 cells of age & income (age 18 to 40, income 0 to 50)``.

        """
        count = len(row_positions) * len(column_positions)
        noun = "cell" if count == 1 else "cells"
        rows = self.rows.range_text(row_positions)
        columns = self.columns.range_text(column_positions)
        first, second = self.rows.feature_name, self.columns.feature_name
        return f"{count} {noun} of {self.term_name} ({first} {rows}, {second} {columns})"


def pair_term_names(ebm: ExplainableBoostingModel) -> list[str]:
    """List the names of the pair terms of a model, as ``interpret`` writes them.

    Parameters
    ----------
    ebm : ExplainableBoostingModel
        The fitted EBM.

    Returns
    -------
    list[str]
        The name of each term of two features.

    """
    return [
        name for name, features in zip(ebm.term_names_, ebm.term_features_, strict=True) if len(features) == _PAIR_SIZE
    ]


def _axis(ebm: ExplainableBoostingModel, term: int, feature_index: int, axis: int) -> TermView:
    return TermView(
        ebm,
        feature_index,
        ebm.feature_names_in_[feature_index],
        normalize_feature_type(ebm.feature_types_in_[feature_index]),
        term,
        np.asarray(ebm.term_scores_[term]).shape[axis] - 2,
        term_size=_PAIR_SIZE,
    )


def pair_view(ebm: ExplainableBoostingModel, term_name: str) -> PairView:
    """Find a pair term by its name.

    Parameters
    ----------
    ebm : ExplainableBoostingModel
        The fitted EBM. A model with a term of three or more features raises an ``UnsupportedModelError``.
    term_name : str
        The name of the pair term, as ``term_names_`` writes it: ``"a & b"``.

    Returns
    -------
    PairView
        The view of the term.

    Raises
    ------
    SelectionError
        If the model has no pair term with this name.

    """
    model_structure(ebm)
    pairs = pair_term_names(ebm)
    if term_name not in pairs:
        msg = f"The model has no pair term {term_name!r}. The pair terms are {pairs}."
        raise SelectionError(msg)
    term = list(ebm.term_names_).index(term_name)
    first, second = ebm.term_features_[term]
    return PairView(ebm, term, term_name, _axis(ebm, term, first, 0), _axis(ebm, term, second, 1))
