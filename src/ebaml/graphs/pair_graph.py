"""The graph of a pair term of an EBM: a table of scores, with one feature on the rows and one on the columns.

A pair term adds a score for each pair of bins to the scores of the main effects. ``PairGraph`` holds that table,
simplifies it, and writes it as text for the LLM. ``EBMGraph`` does the same for the main effect of one feature.
"""

from collections.abc import Callable, Sequence
from typing import Self

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.core.custom_types import (
    AxisPrecision,
    ExplainableBoostingModel,
    FeatureType,
    Normalization,
    XValues,
    normalize_feature_type,
)
from ebaml.core.exceptions import EBMGraphShapeError, InvalidOptionError, OptionRangeError
from ebaml.graphs.bin_groups import group_starts
from ebaml.graphs.ebm_graph import GraphSeries
from ebaml.graphs.feature_bins import feature_bins
from ebaml.graphs.graph_fitting import (
    MAX_SIMPLIFICATION_STEPS,
    SIMPLIFICATION_STEP,
    BudgetCheck,
    BudgetRequest,
    auto_y_precision,
    fit_to_budget,
)
from ebaml.graphs.graph_outputs import normalized, select_outputs
from ebaml.graphs.graph_text import JSONKeys, confidence_factor, rounded_x_vals
from ebaml.graphs.model_kinds import model_kind
from ebaml.graphs.model_structure import model_structure
from ebaml.graphs.pair_text import parse_pair_text

# the default token budget of the text of a pair term
PAIR_MAX_TOKENS = 16000

# a pair term has a cell for each pair of bins, so it may merge further than the graph of a feature: up to 30 %. The
# text then says how far a score can be from the model (_coarse_note).
MAX_PAIR_SIMPLIFICATION_STEPS = 300

# the number of features of a pair term
_PAIR_SIZE = 2

# the preamble that describes a pair term to the LLM
_DESCRIPTION = (
    "This graph represents a pair term: the joint effect of two features, which the model adds to the effect of each"
    " feature alone. The rows are the bins of the row feature, and the columns are the bins of the column feature."
    " The 'Columns' line lists the column bins in order. Each key of the 'Means' line is a row bin, and its list holds"
    " the score of each column bin, in the order of the 'Columns' line. The bounds lines have the same layout. A"
    " continuous feature has intervals as bins, where the function predicts the same value, and a categorical feature"
    " has its categories.\n\n"
)

# the preamble that a pair term of a multiclass classifier adds after the preamble of the pair term
_MULTICLASS_DESCRIPTION = (
    "The model is a multiclass classifier, so the graph has one series of means and bounds for each class. A line"
    " 'Class: <name>' starts the series of each class. In every cell, the scores have the same mean over all the"
    " classes of the model, so only the differences between the classes change the predicted probabilities.\n\n"
)


@attrs.frozen
class PairAxis:
    """One axis of a pair term: a feature and its bins.

    Attributes
    ----------
    feature_name: str
        The name of the feature.
    feature_type: FeatureType
        The type of the feature: continuous or nominal.
    x_vals: XValues
        The intervals of a continuous feature, or the categories of a nominal one, in the order of the scores.

    """

    feature_name: str
    feature_type: FeatureType = attrs.field(converter=normalize_feature_type)
    x_vals: XValues

    @property
    def simplifiable(self) -> bool:
        """Whether neighbouring bins can merge: the bins of a continuous feature have an order, and categories do not.

        Returns
        -------
        bool
            True for a continuous feature.

        """
        return self.feature_type is FeatureType.CONTINUOUS

    @property
    def text_type(self) -> FeatureType:
        """The type that the text names: a nominal feature is categorical, as in the text of ``EBMGraph``.

        Returns
        -------
        FeatureType
            ``categorical`` for a nominal feature, and the type of the feature otherwise.

        """
        return FeatureType.CATEGORICAL if self.feature_type is FeatureType.NOMINAL else self.feature_type

    def merged(self, starts: Sequence[int]) -> Self:
        """Merge each group of neighbouring bins into one bin.

        Parameters
        ----------
        starts: Sequence[int]
            The first bin of each group, in order. The first entry is 0, and group ``k`` ends where group ``k + 1``
            starts.

        Returns
        -------
        PairAxis
            The axis with one interval for each group, from the low end of its first bin to the high end of its last.

        """
        lasts = [start - 1 for start in starts[1:]] + [len(self.x_vals) - 1]
        # only a continuous axis merges, and its bins are intervals of numbers, so float() changes no value
        intervals = [
            (float(self.x_vals[first][0]), float(self.x_vals[last][1]))
            for first, last in zip(starts, lasts, strict=True)
        ]
        return attrs.evolve(self, x_vals=intervals)


def _as_scores(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Convert the scores or the standard deviations of a pair term to an array of floats.

    Parameters
    ----------
    values: npt.ArrayLike
        The values, as nested sequences or as an array.

    Returns
    -------
    npt.NDArray[np.float64]
        The values as a new array of floats.

    """
    return np.array(values, dtype=float)


def _rows_object(row_keys: JSONKeys, values: npt.NDArray[np.float64], y_axis_precision: int) -> str:
    """Write one line of a pair term: a JSON object from each row bin to the list of the values of its columns.

    The function lives at module level, and not inside ``PairGraph.to_body_text``: beartype wraps a function when Python
    defines it, so a function defined inside a method gets a new wrapper at each call.

    Parameters
    ----------
    row_keys: JSONKeys
        The keys of the row bins.
    values: npt.NDArray[np.float64]
        The value of each cell: one row for each row bin and one column for each column bin.
    y_axis_precision: int
        The number of decimals of the values.

    Returns
    -------
    str
        The JSON object, with each value written as rounded.

    """
    rounded = np.round(values, y_axis_precision).astype(str)
    return row_keys.object("[" + ", ".join(cells) + "]" for cells in rounded)


@attrs.frozen(kw_only=True)
class PairTextOptions:
    """How to write the text of a pair term. The options have the meaning of the options of ``EBMGraph.to_text``.

    Attributes
    ----------
    include_description: bool, default=True
        Whether to include a short preamble that tells the LLM how to read the table.
    x_axis_precision: int, optional
        The number of decimals of the ends of the intervals. If not provided, the ends stay as they are.
    y_axis_precision: int | "auto", optional
        The number of decimals of the scores. If not provided or "auto", it is found from the range of the scores.
    confidence_bounds: bool, default=True
        Whether to include confidence bounds.
    confidence_level: float, default=0.95
        The confidence level of the bounds, between 0 and 1, both excluded.
    max_tokens: int, default=PAIR_MAX_TOKENS
        The token budget of the text. A table has many cells, so its default budget is larger than the budget of the
        graph of one feature.
    overbudget_percent: int, default=50
        How far above max_tokens (in percent) the estimate may go before the graph is too large.

    """

    include_description: bool = True
    x_axis_precision: int | None = None
    y_axis_precision: AxisPrecision = None
    confidence_bounds: bool = True
    confidence_level: float = 0.95
    max_tokens: int = PAIR_MAX_TOKENS
    overbudget_percent: int = 50


@attrs.frozen
class _Table:
    """The scores and the standard deviations of a pair term, with the rows on the first axis."""

    scores: npt.NDArray[np.float64]
    stds: npt.NDArray[np.float64]

    def merged_rows(self, starts: Sequence[int]) -> "_Table":
        """Merge each group of neighbouring rows into its first row.

        Parameters
        ----------
        starts: Sequence[int]
            The first row of each group.

        Returns
        -------
        _Table
            The scores of the first row of each group, and the largest standard deviation of each cell in the group,
            so that no cell gets a narrower confidence band than it has in the original graph.

        """
        # the groups are runs of neighbouring rows, so reduceat over the first row of each group reduces each run
        return _Table(self.scores[list(starts)], np.maximum.reduceat(self.stds, list(starts), axis=0))

    def transposed(self) -> "_Table":
        """Swap the rows and the columns. The classes of a multiclass term stay on the last axis.

        Returns
        -------
        _Table
            The table with the columns on the first axis.

        """
        return _Table(np.swapaxes(self.scores, 0, 1), np.swapaxes(self.stds, 0, 1))


@attrs.define
class PairGraph:
    """The graph of a pair term of an Explainable Boosting Machine.

    The scores have one row for each bin of the row feature and one column for each bin of the column feature. A
    pair term of a multiclass classifier has a third axis with one score per class, and ``classes`` names it.

    Attributes
    ----------
    term_name: str
        The name of the term, as ``interpret`` writes it: ``"a & b"``.
    row, column: PairAxis
        The two features of the term, in the order of the term.
    scores: npt.NDArray[np.float64]
        The score of each cell: shape (rows, columns), or (rows, columns, classes).
    stds: npt.NDArray[np.float64]
        The standard deviation of each score, with the shape of the scores.
    classes: Sequence[str]
        The class of each score of a cell. Empty for a term with one output.

    Raises
    ------
    EBMGraphShapeError
        If the scores or the standard deviations do not have one row per row bin, one column per column bin and one
        score per class.

    """

    term_name: str
    row: PairAxis
    column: PairAxis
    scores: npt.NDArray[np.float64] = attrs.field(converter=_as_scores)
    stds: npt.NDArray[np.float64] = attrs.field(converter=_as_scores)
    classes: Sequence[str] = ()

    def __attrs_post_init__(self) -> None:
        """Check that the scores and the standard deviations fit the bins and the classes.

        Raises
        ------
        EBMGraphShapeError
            If a shape does not fit.

        """
        expected = (len(self.row.x_vals), len(self.column.x_vals)) + ((len(self.classes),) if self.classes else ())
        if not self.scores.shape == self.stds.shape == expected:
            msg = (
                f"The graph of {self.term_name} has scores of shape {self.scores.shape} and stds of shape"
                f" {self.stds.shape}, but its bins and classes need the shape {expected}."
            )
            raise EBMGraphShapeError(msg)

    @classmethod
    def from_ebm(
        cls,
        ebm: ExplainableBoostingModel,
        term_name: str,
        normalization: Normalization | str = Normalization.NONE,
        *,
        use_feature_bounds: bool = True,
        classes: Sequence[str] | None = None,
    ) -> Self:
        """Extract the graph of a pair term from an Explainable Boosting Machine.

        Parameters
        ----------
        ebm: ExplainableBoostingModel
            The EBM model. A model with a term of three or more features raises ``UnsupportedModelError``
            (``model_structure``).
        term_name: str
            The name of the pair term, as ``ebm.term_names_`` writes it: ``"a & b"``.
        normalization: Normalization | str, default=Normalization.NONE
            How to shift all the scores of the term by one constant. ``normalized`` raises ``InvalidOptionError`` for
            a value that is not valid.
        use_feature_bounds: bool, default=True
            If True, the first and the last interval of a continuous feature end at the minimum and the maximum of
            the feature. If False, they end at -inf and inf.
        classes: Sequence[str], optional
            The classes to keep for a multiclass classifier, in the order to show them, as ``EBMGraph.from_ebm``
            reads them.

        Returns
        -------
        PairGraph
            The graph. The scores of each cell of a multiclass classifier are centred over all the classes of the
            model, as in ``EBMGraph.from_ebm``.

        Raises
        ------
        InvalidOptionError
            If the model has no pair term of that name.

        """
        model_structure(ebm)
        pair_terms = [
            name
            for name, features in zip(ebm.term_names_, ebm.term_features_, strict=True)
            if len(features) == _PAIR_SIZE
        ]
        if term_name not in pair_terms:
            raise InvalidOptionError(term_name, pair_terms)
        term = list(ebm.term_names_).index(term_name)
        axes = [
            PairAxis(
                ebm.feature_names_in_[feature_index],
                ebm.feature_types_in_[feature_index],
                feature_bins(ebm, feature_index, term_size=_PAIR_SIZE, use_feature_bounds=use_feature_bounds),
            )
            for feature_index in ebm.term_features_[term]
        ]
        # drop the missing and the unseen bin of each axis
        scores = np.asarray(ebm.term_scores_[term], dtype=float)[1:-1, 1:-1]
        stds = np.asarray(ebm.standard_deviations_[term], dtype=float)[1:-1, 1:-1]
        cells = scores.shape[:2]
        # the outputs are selected for each cell, so the cells become the rows of one table
        selected = select_outputs(
            model_kind(ebm).outputs,
            term_name,
            scores.reshape(cells[0] * cells[1], *scores.shape[2:]),
            stds.reshape(cells[0] * cells[1], *stds.shape[2:]),
            classes,
        )
        output_shape = cells + selected.scores.shape[1:]
        return cls(
            term_name,
            axes[0],
            axes[1],
            normalized(selected.scores, normalization).reshape(output_shape),
            selected.stds.reshape(output_shape),
            selected.classes,
        )

    @property
    def simplifiable(self) -> bool:
        """Whether one of the axes can merge its bins.

        Returns
        -------
        bool
            True if the row or the column feature is continuous.

        """
        return self.row.simplifiable or self.column.simplifiable

    def simplify(self, min_variation_per_cent: float = 0.0) -> Self:
        """Merge the neighbouring rows, then the neighbouring columns, whose scores change little.

        The rows merge as the bins of ``EBMGraph.simplify`` merge: a row joins the group of the rows above it if no
        score of the row differs from the score of the first row of the group by more than the threshold. The columns
        of the merged table then merge in the same way. Only the axis of a continuous feature merges. A merged cell
        shows the score of the first cell of its group, and the largest standard deviation of the group.

        Each score of the original table differs from the score that its merged cell shows by at most two thresholds:
        one for the rows and one for the columns. A property test checks this bound, and no Lean proof covers it.

        Parameters
        ----------
        min_variation_per_cent: float, default=0.0
            The threshold, as a share of the range of the scores of the term (from 0 to 1).

        Returns
        -------
        PairGraph
            The simplified graph.

        Raises
        ------
        InvalidOptionError
            If neither feature is continuous.
        OptionRangeError
            If min_variation_per_cent is not between 0 and 1.

        """
        if not self.simplifiable:
            raise InvalidOptionError(self.row.feature_type, [FeatureType.CONTINUOUS])
        if not 0 <= min_variation_per_cent <= 1:
            msg = f"min_variation_per_cent must be between 0 and 1. Got {min_variation_per_cent}."
            raise OptionRangeError(msg)
        threshold = float(np.max(self.scores) - np.min(self.scores)) * min_variation_per_cent
        table, row, column = _Table(self.scores, self.stds), self.row, self.column
        if row.simplifiable:
            starts = group_starts(table.scores.reshape(len(row.x_vals), -1), threshold)
            table, row = table.merged_rows(starts), row.merged(starts)
        if column.simplifiable:
            # the columns are the rows of the transposed table
            flipped = table.transposed()
            starts = group_starts(flipped.scores.reshape(len(column.x_vals), -1), threshold)
            table, column = flipped.merged_rows(starts).transposed(), column.merged(starts)
        return attrs.evolve(self, row=row, column=column, scores=table.scores, stds=table.stds)

    def series(self) -> list[GraphSeries]:
        """Split the table into one table for each output.

        Returns
        -------
        list[GraphSeries]
            One series for a term with one output, else one series per class. The scores of a series have one row per
            row bin and one column per column bin.

        """
        if not self.classes:
            return [GraphSeries(None, self.scores, self.stds)]
        return [
            GraphSeries(label, self.scores[:, :, column], self.stds[:, :, column])
            for column, label in enumerate(self.classes)
        ]

    def to_body_text(
        self,
        *,
        x_axis_precision: int | None,
        y_axis_precision: int,
        confidence_bounds: bool,
        confidence_level: float,
    ) -> str:
        """Render the lines of text (names, types, columns, means and optional bounds) that follow the preamble.

        Parameters
        ----------
        x_axis_precision: int, optional
            The number of decimals of the ends of the intervals. If None, the ends stay as they are.
        y_axis_precision: int
            The number of decimals of the scores.
        confidence_bounds: bool
            Whether to include confidence bounds.
        confidence_level: float
            The confidence level of the bounds.

        Returns
        -------
        str
            The text of the graph, without the preamble. A multiclass graph has a ``Class:`` line before the means and
            the bounds of each class.

        """
        row_keys = JSONKeys.of(rounded_x_vals(self.row.x_vals, x_axis_precision))
        column_keys = JSONKeys.of(rounded_x_vals(self.column.x_vals, x_axis_precision))

        prompt = (
            f"Term Name: {self.term_name}\n"
            f"Row Feature Name: {self.row.feature_name}\n"
            f"Row Feature Type: {self.row.text_type}\n"
            f"Column Feature Name: {self.column.feature_name}\n"
            f"Column Feature Type: {self.column.text_type}\n"
            f"Columns: [{', '.join(column_keys.texts)}]\n"
        )
        for series in self.series():
            if series.label is not None:
                prompt += f"Class: {series.label}\n"
            prompt += f"Means: {_rows_object(row_keys, series.scores, y_axis_precision)}\n"
            if confidence_bounds:
                factor = confidence_factor(confidence_level)
                for label, sign in (("Lower", -1), ("Upper", 1)):
                    prompt += (
                        f"{label} Bounds ({confidence_level * 100:.10g}%-Confidence Interval):"
                        f" {_rows_object(row_keys, series.scores + sign * factor * series.stds, y_axis_precision)}\n"
                    )
        return prompt

    def to_text(
        self,
        options: PairTextOptions | None = None,
        *,
        check_budget: BudgetCheck | None = None,
        on_render: Callable[[Self], None] | None = None,
    ) -> str:
        """Convert the graph to the text that the LLM reads.

        A graph with a continuous feature is simplified until its text fits the token budget. If the bins merge by more
        than 10 % of the range of the scores, the text starts with a note that says so, because a small pattern can
        then be missing. The note comes with or without the description.

        Parameters
        ----------
        options: PairTextOptions, optional
            The precision, the bounds and the token budget of the text. If not provided, the defaults of
            ``PairTextOptions`` apply.
        check_budget: BudgetCheck, optional
            Estimates the tokens of a text, as for ``EBMGraph.to_text``. If not provided, the text is not checked, and
            the budget of ``options`` has no effect.
        on_render: Callable[[PairGraph], None], optional
            Called once with the graph that the returned text renders: the graph after the simplification.

        Returns
        -------
        str
            The text of the graph. ``fit_to_budget`` raises ``EBMGraphSimplificationError`` or
            ``EBMGraphTokenLimitError``, with the fix steps, if the text cannot fit the budget.

        """
        options = PairTextOptions() if options is None else options
        y_axis_precision = options.y_axis_precision
        if y_axis_precision in {None, "auto"}:
            y_axis_precision = auto_y_precision(self.scores)
        description = _DESCRIPTION + (_MULTICLASS_DESCRIPTION if self.classes else "")

        writer = _PairTextWriter(
            options=options,
            y_axis_precision=y_axis_precision,
            description=description if options.include_description else "",
        )
        fitted = fit_to_budget(
            lambda share: self.simplify(min_variation_per_cent=share) if self.simplifiable else self,
            lambda graph: (graph.row.x_vals, graph.column.x_vals),
            writer.text_of,
            BudgetRequest(
                subject=f"The graph for the pair term {self.term_name}",
                detailed_subject=(
                    f"The graph for the pair term {self.term_name} of {len(self.row.x_vals)} by"
                    f" {len(self.column.x_vals)} bins"
                ),
                max_tokens=options.max_tokens,
                overbudget_percent=options.overbudget_percent,
                check_budget=check_budget,
                simplifiable=self.simplifiable,
                max_steps=MAX_PAIR_SIMPLIFICATION_STEPS,
                fix_steps=(
                    " To fix it, raise max_tokens, leave out the confidence bounds (confidence_bounds=False), fit the"
                    " model with fewer bins for pairs (max_interaction_bins), or remove the term with"
                    f" RemoveTerms([{self.term_name!r}]) in an EditSession."
                ),
            ),
        )
        if on_render is not None:
            on_render(fitted.graph)
        return _coarse_note(fitted.level) + fitted.text

    @classmethod
    def from_text(cls, text: str) -> Self:
        """Parse the textual representation of a pair term back into a graph. The inverse of ``to_text``.

        See ``ebaml.graphs.pair_text.parse_pair_text`` for the details of the format.

        Parameters
        ----------
        text: str
            The text of the pair term, with the confidence bounds included.

        Returns
        -------
        PairGraph
            The graph.

        """
        parsed = parse_pair_text(text)
        return cls(
            parsed.term_name,
            PairAxis(**attrs.asdict(parsed.row, recurse=False)),
            PairAxis(**attrs.asdict(parsed.column, recurse=False)),
            parsed.scores,
            parsed.stds,
            parsed.classes,
        )


def _coarse_note(level: int) -> str:
    """Say how far a score of the text can be from the model, if the bins merged more than those of a feature may.

    Returns
    -------
    str
        The note, or an empty text up to the highest level of the graph of a feature.

    """
    if level <= MAX_SIMPLIFICATION_STEPS:
        return ""
    # the rows and the columns merge one after the other, so a score can move by two thresholds
    share = 2 * level * SIMPLIFICATION_STEP
    return (
        "To keep this text short, neighbouring bins are merged. A score of the model can differ from the score in this"
        f" text by up to {share:.0%} of the range of the scores. So small patterns can be missing, and only the large"
        " patterns are reliable.\n\n"
    )


@attrs.frozen(kw_only=True)
class _PairTextWriter:
    """The settings of one call of ``PairGraph.to_text``, with the method that writes the text of a pair term.

    beartype wraps this method once, when the module loads, and not at each call of ``to_text``, as
    ``_GraphTextWriter`` of ``ebm_graph`` explains.
    """

    options: PairTextOptions
    # the precision of the scores, found from the full table when the options ask for "auto"
    y_axis_precision: int
    # the preamble, or "" for a text without it
    description: str

    def text_of(self, graph: PairGraph) -> str:
        """Write the text of one simplification level of the pair term.

        Parameters
        ----------
        graph: PairGraph
            The pair term at that level.

        Returns
        -------
        str
            The preamble, then the body of the text.

        """
        return self.description + graph.to_body_text(
            x_axis_precision=self.options.x_axis_precision,
            y_axis_precision=self.y_axis_precision,
            confidence_bounds=self.options.confidence_bounds,
            confidence_level=self.options.confidence_level,
        )
