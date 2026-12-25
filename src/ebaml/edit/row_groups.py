"""Describe a group of rows: how many there are, what the model predicts for them, and how often it is right.

The group is the rows that meet some conditions (``ebaml.edit.row_conditions``). Two calls compare two groups. Each
prediction comes from the model itself, and a metric needs the true outcome of each row.
"""

import functools
from collections.abc import Sequence

import attrs
import narwhals as nw
import numpy as np
import numpy.typing as npt

from ebaml.core.custom_types import ClassLabel, ExplainableBoostingModel, Frame
from ebaml.edit.data_effect import ModelPredictions
from ebaml.edit.edit_effect import Metrics, model_metrics, model_rows
from ebaml.edit.row_bins import RowBins
from ebaml.edit.row_conditions import RowCondition, matching_rows
from ebaml.graphs.model_kinds import BinaryClassifier, ModelKind, MulticlassClassifier, model_kind


@attrs.frozen
class ClassPrediction:
    """What a classifier predicts for a group: one entry for each class.

    Attributes
    ----------
    label: ClassLabel
        The class.
    row_count: int
        The rows of the group with this predicted class.
    mean_probability: float
        The mean over the group of the probability of this class.

    """

    label: ClassLabel
    row_count: int
    mean_probability: float


@attrs.frozen
class RowGroup:
    """A group of rows with the predictions and, with labels, the metrics of the model on it.

    Attributes
    ----------
    row_count: int
        The rows that meet every condition.
    total_rows: int
        The rows of the data.
    rows: tuple[int, ...]
        The positions of the first rows of the group, as many as the caller asks for.
    class_predictions: tuple[ClassPrediction, ...]
        The predictions of a classifier. It is empty for a regressor and for an empty group.
    mean_value: float | None
        The mean predicted value of a regressor. It is ``None`` for a classifier and for an empty group.
    metrics: Metrics | None
        The metrics on the group. ``None`` without labels, and for an empty group.
    wrong_row_count: int | None
        The rows whose predicted class differs from the label. ``None`` without labels, and for a regressor.
    wrong_rows: tuple[int, ...]
        The positions of the first wrong rows, as many as the caller asks for.

    """

    row_count: int
    total_rows: int
    rows: tuple[int, ...]
    class_predictions: tuple[ClassPrediction, ...] = ()
    mean_value: float | None = None
    metrics: Metrics | None = None
    wrong_row_count: int | None = None
    wrong_rows: tuple[int, ...] = ()


@attrs.frozen(eq=False)
class _Scored:
    """The rows of a group: their positions, the predictions of the model, and the labels if the caller has them."""

    positions: npt.NDArray[np.intp]
    predictions: ModelPredictions
    labels: npt.NDArray[np.generic] | None
    row_limit: int


@functools.singledispatch
def _describe(_kind: ModelKind, group: RowGroup, scored: _Scored) -> RowGroup:
    """Add the predictions of a regressor to a group. The classifiers register their own function.

    Returns
    -------
    RowGroup
        The group with the mean value.

    """
    return attrs.evolve(group, mean_value=float(np.mean(scored.predictions.predicted().astype(float))))


@_describe.register(BinaryClassifier)
@_describe.register(MulticlassClassifier)
def _describe_classes(
    kind: BinaryClassifier | MulticlassClassifier,
    group: RowGroup,
    scored: _Scored,
) -> RowGroup:
    predicted = scored.predictions.predicted()
    means: list[float] = scored.predictions.probabilities().mean(axis=0).tolist()
    described = attrs.evolve(
        group,
        class_predictions=tuple(
            ClassPrediction(label, int(np.count_nonzero(predicted == label)), mean)
            for label, mean in zip(kind.classes, means, strict=True)
        ),
    )
    if scored.labels is None:
        return described
    wrong = scored.positions[predicted != scored.labels]
    return attrs.evolve(described, wrong_row_count=len(wrong), wrong_rows=tuple(wrong[: scored.row_limit].tolist()))


def describe_rows(
    ebm: ExplainableBoostingModel,
    data: Frame,
    conditions: Sequence[RowCondition] = (),
    *,
    labels: npt.NDArray[np.generic] | None = None,
    row_limit: int = 20,
) -> RowGroup:
    """Count the rows that meet every condition, and describe the predictions of the model for them.

    Parameters
    ----------
    ebm: ExplainableBoostingModel
        The fitted EBM.
    data: Frame
        The rows, with a column for each feature of the model, or ``InvalidInstanceError`` names the missing ones. Wrap
        a pandas or polars frame with ``narwhals.from_native``.
    conditions: Sequence[RowCondition]
        The conditions. With none, the group is every row.
    labels: npt.NDArray[np.generic], optional
        The true outcome of each row of the data.
    row_limit: int
        The most positions in ``rows`` and in ``wrong_rows``.

    Returns
    -------
    RowGroup
        The counts, the predictions and the metrics.

    """
    columns = model_rows(ebm, data)
    mask = matching_rows(data, conditions)
    positions = np.flatnonzero(mask)
    group = RowGroup(len(positions), len(data), tuple(positions[:row_limit].tolist()))
    if not group.row_count:
        return group
    rows = columns.filter(nw.new_series("group", mask, backend=nw.get_native_namespace(columns)))
    predictions = ModelPredictions(ebm, RowBins(rows.to_native()))
    group_labels = None if labels is None else labels[mask]
    if group_labels is not None:
        group = attrs.evolve(group, metrics=model_metrics(predictions, group_labels))
    return _describe(model_kind(ebm), group, _Scored(positions, predictions, group_labels, row_limit))
