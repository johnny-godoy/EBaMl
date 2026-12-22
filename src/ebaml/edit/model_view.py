"""The main-effect term of one feature, seen as a row of bins that an edit addresses.

``term_scores_`` has one row for the missing bin first and one row for the unseen bin last, so the position of a real
bin in ``term_scores_`` is one more than its position in the graph. A *position* in this package is an index of
``term_scores_``. A *bin number* is an index among the real bins, counted from 0, as in the graph text.

A multiclass classifier has one score for each class in each bin, so its term scores have one *column* for each class.
A view of one column reads the scores of one class. A binary classifier and a regressor have one score in each bin, and
their views have no column.
"""

import math
import operator
from collections.abc import Sequence
from typing import Protocol, cast, runtime_checkable

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.core.custom_types import (
    PANDAS_NA_TYPE,
    BinRange,
    ClassLabel,
    ExplainableBoostingModel,
    FeatureType,
    FeatureValue,
    normalize_feature_type,
)
from ebaml.core.exceptions import SelectionError
from ebaml.graphs.model_kinds import model_kind
from ebaml.graphs.terms import main_term

ORDERED_TYPES = (FeatureType.CONTINUOUS, FeatureType.ORDINAL)
MISSING_POSITION = 0
_LABEL_LIMIT = 6


def _format_number(value: float) -> str:
    """Write a number with at most six significant digits.

    Returns
    -------
    str
        The text of the number.

    """
    return format(value, ".6g")


def _is_missing(value: FeatureValue) -> bool:
    # a missing category arrives as None, as NaN from pandas, or as pd.NA from a nullable column
    return value is None or isinstance(value, PANDAS_NA_TYPE) or (isinstance(value, float) and math.isnan(value))


def class_text(class_label: ClassLabel | None) -> str:
    """Name the class of an edit for its text.

    Returns
    -------
    str
        For example `` for the class 'low'``, or an empty text for an edit with no class.

    """
    return "" if class_label is None else f" for the class {class_label!r}"


def interval_label(left: float, right: float) -> str:
    """Name a range of values, as the report names a continuous bin.

    Returns
    -------
    str
        For example ``95.5 to 105``.

    """
    return f"{_format_number(left)} to {_format_number(right)}"


@attrs.frozen(eq=False)
class TermView:
    """The main-effect term of one feature in one EBM.

    The view reads the model on demand, so it shows the scores that the model holds when you read them. ``column`` is
    the class whose scores the view reads in a multiclass model, and ``class_label`` names that class. Both are ``None``
    for a view of every score. ``term_size`` is the number of features of the term that holds the bins: 1 for a main
    effect, and 2 for one axis of a pair term, which reads the cuts of its own level (``interpret`` keeps one level of
    cuts for each term size).
    """

    ebm: ExplainableBoostingModel
    feature_index: int
    feature_name: str
    feature_type: FeatureType
    term: int
    real_bin_count: int
    column: int | None = None
    class_label: ClassLabel | None = None
    term_size: int = 1

    @property
    def ordered(self) -> bool:
        """Whether the bins have an order that an edit can use (a continuous or an ordinal feature)."""
        return self.feature_type in ORDERED_TYPES

    @property
    def unseen_position(self) -> int:
        """The position of the unseen bin, which is the last row of the term."""
        return self.real_bin_count + 1

    @property
    def all_scores(self) -> npt.NDArray[np.float64]:
        """The scores of every row of the term, with one column for each class of a multiclass model."""
        return np.asarray(self.ebm.term_scores_[self.term], dtype=float)

    @property
    def scores(self) -> npt.NDArray[np.float64]:
        """The scores of every row of the term in the column of the view, the missing bin first and the unseen bin last.

        A view with no column gives every score: one per row for a binary classifier and a regressor, and one row of
        scores per bin for a multiclass model.
        """
        scores = self.all_scores
        return scores if self.column is None else scores[:, self.column]

    def class_text(self) -> str:
        """Name the class of the view for the text of an edit, as the function ``class_text`` does.

        Returns
        -------
        str
            The text of the class, or an empty text for a model with one score per bin.

        """
        return class_text(self.class_label)

    @property
    def weights(self) -> npt.NDArray[np.float64]:
        """The training weight of every row of the term."""
        return np.asarray(self.ebm.bin_weights_[self.term], dtype=float)

    def is_real(self, positions: Sequence[int]) -> bool:
        """Tell whether every position is a real bin, and not the missing bin or the unseen bin.

        Returns
        -------
        bool
            ``True`` if no position is the missing bin or the unseen bin.

        """
        return all(1 <= position <= self.real_bin_count for position in positions)

    def categories(self) -> list[str]:
        """List the categories of a nominal or ordinal feature, in the order of the bins.

        Returns
        -------
        list[str]
            The category of each real bin.

        Raises
        ------
        SelectionError
            If the feature is continuous.

        """
        if self.feature_type is FeatureType.CONTINUOUS:
            msg = f"The feature {self.feature_name!r} is continuous, so its bins have no categories."
            raise SelectionError(msg)
        names = cast(dict[str, int], self._level())
        return [name for name, _ in sorted(names.items(), key=operator.itemgetter(1))]

    # nosemgrep: ebaml-return-attrs-not-container -- the cuts or the categories of one feature, which is the data
    def _level(self) -> dict[str, int] | npt.NDArray[np.float64]:
        # the cuts of a continuous feature, or the bin of each category of a nominal one
        levels = self.ebm.bins_[self.feature_index]
        return cast(dict[str, int] | npt.NDArray[np.float64], levels[min(self.term_size, len(levels)) - 1])

    def _cuts(self) -> list[float]:
        cuts: list[float] = np.asarray(self._level(), dtype=float).tolist()
        return cuts

    # nosemgrep: ebaml-return-attrs-not-container -- each item is a homogeneous interval of one bin
    def bin_edges(self) -> list[BinRange]:
        """List the left and the right edge of each real bin of a continuous feature.

        The first left edge and the last right edge are the bounds that the model saw.

        Returns
        -------
        list[BinRange]
            One edge pair for each real bin.

        """
        low, high = (float(bound) for bound in self.ebm.feature_bounds_[self.feature_index])
        cuts = self._cuts()
        return list(zip([low, *cuts], [*cuts, high], strict=True))

    def left_edges(self) -> npt.NDArray[np.float64]:
        """Give the place of each real bin on the x axis: its left edge, or its number for an ordinal feature.

        Returns
        -------
        npt.NDArray[np.float64]
            One value for each real bin.

        Raises
        ------
        SelectionError
            If the feature has no order.

        """
        if self.feature_type is FeatureType.CONTINUOUS:
            return np.array([left for left, _ in self.bin_edges()], dtype=float)
        if self.feature_type is FeatureType.ORDINAL:
            return np.arange(self.real_bin_count, dtype=float)
        msg = f"The feature {self.feature_name!r} is {self.feature_type}, so its bins have no order."
        raise SelectionError(msg)

    def positions_of(self, values: Sequence[FeatureValue] | npt.NDArray[np.generic]) -> npt.NDArray[np.int64]:
        """Find the bin of each value, as ``interpret`` bins it.

        A value equal to a cut falls in the bin above the cut. A missing value falls in the missing bin, and a category
        that the model did not see falls in the unseen bin.

        Parameters
        ----------
        values : Sequence[FeatureValue] | npt.NDArray[np.generic]
            The values of the feature, one for each row.

        Returns
        -------
        npt.NDArray[np.int64]
            The position in ``term_scores_`` of the bin of each value.

        """
        if self.feature_type is FeatureType.CONTINUOUS:
            numbers = np.asarray(values, dtype=float)
            missing = np.isnan(numbers)
            positions = np.searchsorted(np.asarray(self._cuts()), np.where(missing, 0.0, numbers), side="right") + 1
            return np.where(missing, MISSING_POSITION, positions).astype(np.int64)
        known = {name: position + 1 for position, name in enumerate(self.categories())}
        return np.array(
            [
                MISSING_POSITION if _is_missing(value) else known.get(str(value), self.unseen_position)
                for value in np.asarray(values, dtype=object).tolist()
            ],
            dtype=np.int64,
        )

    def label(self, position: int) -> str:
        """Name the bin at a position, as the report shows it.

        Parameters
        ----------
        position : int
            The index in ``term_scores_``.

        Returns
        -------
        str
            ``missing``, ``unseen``, a pair of edges for a continuous bin, or the category.

        """
        if position == MISSING_POSITION:
            return "missing"
        if position == self.unseen_position:
            return "unseen"
        if self.feature_type is FeatureType.CONTINUOUS:
            return interval_label(*self.bin_edges()[position - 1])
        return self.categories()[position - 1]

    def describe_positions(self, positions: Sequence[int]) -> str:
        """Describe a group of bins for the text of an edit.

        Parameters
        ----------
        positions : Sequence[int]
            The positions in ``term_scores_``, in increasing order.

        Returns
        -------
        str
            For example ``6 bins of age (95.5 to 105)``.

        """
        if len(positions) == 1 and not self.is_real(positions):
            return f"the {self.label(positions[0])} bin of {self.feature_name}"
        count = len(positions)
        noun = "bin" if count == 1 else "bins"
        return f"{count} {noun} of {self.feature_name} ({self.range_text(positions)})"

    def range_text(self, positions: Sequence[int]) -> str:
        """Name the range that a group of bins covers.

        Parameters
        ----------
        positions : Sequence[int]
            The positions in ``term_scores_``, in increasing order.

        Returns
        -------
        str
            The edges of a continuous range, or the names of the bins.

        """
        if self.feature_type is FeatureType.CONTINUOUS and self.is_real(positions):
            edges = self.bin_edges()
            first_left = edges[positions[0] - 1][0]
            last_right = edges[positions[-1] - 1][1]
            return interval_label(first_left, last_right)
        labels = [self.label(position) for position in positions]
        if len(labels) > _LABEL_LIMIT:
            return f"{labels[0]} to {labels[-1]}"
        return ", ".join(labels)


def term_view(ebm: ExplainableBoostingModel, feature: str) -> TermView:
    """Find the main-effect term of a feature by its name.

    Parameters
    ----------
    ebm : ExplainableBoostingModel
        The fitted EBM.
    feature : str
        The name of the feature, as in ``feature_names_in_``.

    Returns
    -------
    TermView
        The view of the term.

    Raises
    ------
    SelectionError
        If the model has no feature with this name.

    """
    names = list(ebm.feature_names_in_)
    if feature not in names:
        msg = f"The model has no feature {feature!r}. The features are {names}."
        raise SelectionError(msg)
    feature_index = names.index(feature)
    term = main_term(ebm, feature_index)
    real_bin_count = len(ebm.term_scores_[term]) - 2
    return TermView(
        ebm,
        feature_index,
        feature,
        normalize_feature_type(ebm.feature_types_in_[feature_index]),
        term,
        real_bin_count,
    )


def interaction_names(ebm: ExplainableBoostingModel, feature_name: str) -> tuple[str, ...]:
    """List the pair terms that still use a feature.

    Parameters
    ----------
    ebm : ExplainableBoostingModel
        The fitted EBM.
    feature_name : str
        The name of the feature.

    Returns
    -------
    tuple[str, ...]
        The name of each term with two or more features, one of them this feature.

    """
    feature_index = list(ebm.feature_names_in_).index(feature_name)
    return tuple(
        name
        for name, features in zip(ebm.term_names_, ebm.term_features_, strict=True)
        if len(features) > 1 and feature_index in features
    )


@runtime_checkable  # beartype checks the bound of the type variable of class_views at run time
class _ClassColumnView(Protocol):
    """A view of a term that can read one class column: a main effect or a pair term."""

    @property
    def ebm(self) -> ExplainableBoostingModel:
        """The model that the view reads."""
        ...


def class_views[View: _ClassColumnView](view: View, class_label: ClassLabel | None) -> tuple[View, ...]:
    """Give the views of the classes that an edit changes.

    A binary classifier and a regressor have one score in each bin or cell, so the edit takes no class, and the view
    stays as it is. A multiclass classifier has one score per class. ``None`` then gives one view for each class, and a
    class label gives the view of that class.

    Parameters
    ----------
    view : TermView | PairView
        The view of the term, with no column.
    class_label : ClassLabel | None
        The class to edit, or ``None`` for every class.

    Returns
    -------
    tuple[TermView, ...] | tuple[PairView, ...]
        One view for each class to edit, in the order of ``classes_``.

    Raises
    ------
    SelectionError
        If a model with one score per bin gets a class, or a multiclass model has no such class.

    """
    outputs = model_kind(view.ebm).outputs
    if len(outputs) == 1:
        if class_label is not None:
            msg = (
                f"The model has one score in each bin, so an edit takes no class, but it got {class_label!r}."
                " Leave class_label as None."
            )
            raise SelectionError(msg)
        return (view,)
    classes: list[ClassLabel] = np.asarray(view.ebm.classes_).tolist()
    columns = [
        column
        for column, known in enumerate(classes)
        if class_label is None or known == class_label or str(known) == str(class_label)
    ]
    if not columns:
        msg = f"The model has no class {class_label!r}. The classes are {classes}, or None for every class."
        raise SelectionError(msg)
    return tuple(attrs.evolve(view, column=column, class_label=classes[column]) for column in columns)
