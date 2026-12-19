"""The tools that list the bins of a term: a feature with its scores, and the axes of a pair term.

An edit names bins by their number, so an agent reads the bins first. A feature lists its bins with their scores. A pair
term lists the bins of its rows and of its columns with the training weight of each bin, because its scores are a table
that ``get_graph`` gives.
"""

import attrs
import numpy as np

from ebaml.core.custom_types import ClassLabel, FeatureType
from ebaml.edit.edit_session import CURRENT, RevisionInfo
from ebaml.edit.model_view import TermView, interaction_names, term_view
from ebaml.edit.pair_view import pair_term_names, pair_view
from ebaml.mcp.model_store import ModelStore

# the axes of the scores of a pair term, its rows and its columns, and a multiclass model adds an axis of classes
_CELL_AXES = 2


@attrs.frozen
class BinInfo:
    """One bin of a graph, as the edit tools address it.

    ``number`` is the number that ``Bins`` uses, counted from 0 among the real bins. It is ``None`` for the missing bin
    and the unseen bin. ``left`` and ``right`` are the edges of a continuous bin, and ``None`` for any other bin.
    ``score`` is the score of the bin. A multiclass model has one score per class, so ``score`` is ``None`` and
    ``class_scores`` holds the score of each class, in the order of ``BinList.classes``.
    """

    number: int | None
    label: str
    left: float | None
    right: float | None
    score: float | None
    weight: float
    weight_share: float
    class_scores: list[float] | None = None


@attrs.frozen
class BinList:
    """The bins of one feature at one revision, with the training weight and the score of each bin.

    ``classes`` names the classes of a multiclass model, in the order of ``BinInfo.class_scores``. It is empty for a
    model with one score per bin.
    """

    session: RevisionInfo
    feature: str
    feature_type: FeatureType
    bins: list[BinInfo]
    missing: BinInfo
    unseen: BinInfo
    pair_terms_using_feature: list[str]
    classes: list[ClassLabel] = attrs.Factory(list)


@attrs.frozen
class AxisBin:
    """One bin of one axis of a pair term, as the edit tools address it.

    ``number`` is the number that ``Bins`` uses in ``rows`` or ``columns``, counted from 0 among the real bins. It is
    ``None`` for the missing bin and the unseen bin. ``weight`` is the training weight of the cells in the bin.
    """

    number: int | None
    label: str
    left: float | None
    right: float | None
    weight: float
    weight_share: float


@attrs.frozen
class AxisBins:
    """The bins of one axis of a pair term, which are the bins of one feature at the cuts of the pair term."""

    feature: str
    feature_type: FeatureType
    bins: list[AxisBin]
    missing: AxisBin
    unseen: AxisBin


@attrs.frozen
class PairBinList:
    """The bins of the two axes of a pair term at one revision.

    An edit of a pair term selects ``rows`` and ``columns`` with these bin numbers. Pair terms use their own cuts,
    so the bins differ from the bins of the main effect. ``classes`` names the classes of a multiclass model.
    Read the scores of the cells with ``get_graph``.
    """

    session: RevisionInfo
    term: str
    rows: AxisBins
    columns: AxisBins
    classes: list[ClassLabel] = attrs.Factory(list)


def _axis_bins(view: TermView, weights: np.ndarray) -> AxisBins:
    """Describe the bins of one axis of a pair term.

    Returns
    -------
    AxisBins
        The real bins, the missing bin and the unseen bin, with the weight of the cells in each bin.

    """
    total = float(weights.sum())
    edges = view.bin_edges() if view.feature_type is FeatureType.CONTINUOUS else []

    def info(position: int) -> AxisBin:
        real = view.is_real([position])
        left, right = edges[position - 1] if edges and real else (None, None)
        weight = float(weights[position])
        return AxisBin(
            number=position - 1 if real else None,
            label=view.label(position),
            left=left,
            right=right,
            weight=weight,
            weight_share=weight / total if total > 0 else 0.0,
        )

    return AxisBins(
        feature=view.feature_name,
        feature_type=view.feature_type,
        bins=[info(position) for position in range(1, view.real_bin_count + 1)],
        missing=info(0),
        unseen=info(view.unseen_position),
    )


def list_pair_bins(store: ModelStore, term: str, revision: str = CURRENT) -> PairBinList:
    """List the bins of the rows and of the columns of a pair term with their training weight.

    Parameters
    ----------
    store: ModelStore
        The session.
    term: str
        The name of the pair term, as ``list_features`` gives it: ``"a & b"``.
    revision: str, default="current"
        The revision to read. See ``model_summary``.

    Returns
    -------
    PairBinList
        The real bins of each axis in the order of the heat map, then the missing bin and the unseen bin.

    """
    store.editing()
    read = store.read(revision)
    view = pair_view(read.model, term)
    cells = view.weights.reshape(view.weights.shape[0], view.weights.shape[1], -1).sum(axis=2)
    classes = np.asarray(read.model.classes_).tolist() if view.all_scores.ndim > _CELL_AXES else []
    return PairBinList(
        session=read.info,
        term=term,
        rows=_axis_bins(view.rows, cells.sum(axis=1)),
        columns=_axis_bins(view.columns, cells.sum(axis=0)),
        classes=classes,
    )


def list_bins(store: ModelStore, term: str, revision: str = CURRENT) -> BinList | PairBinList:
    """List the bins of a feature, or of a pair term, whichever the name gives.

    Parameters
    ----------
    store: ModelStore
        The session.
    term: str
        The name of the feature, or of a pair term as ``"a & b"``, as ``list_features`` gives it.
    revision: str, default="current"
        The revision to read. See ``model_summary``.

    Returns
    -------
    BinList | PairBinList
        The result of ``list_pair_bins`` for a pair term, and of ``list_feature_bins`` for any other name.

    """
    store.editing()
    if term in pair_term_names(store.read(revision).model):
        return list_pair_bins(store, term, revision)
    return list_feature_bins(store, term, revision)


def list_feature_bins(store: ModelStore, feature: str, revision: str = CURRENT) -> BinList:
    """List the bins of a feature with their training weight and their score.

    Parameters
    ----------
    store: ModelStore
        The session.
    feature: str
        The name of the feature, as ``list_features`` gives it.
    revision: str, default="current"
        The revision to read. See ``model_summary``.

    Returns
    -------
    BinList
        The real bins in the order of the graph, then the missing bin and the unseen bin.

    """
    store.editing()
    read = store.read(revision)
    view = term_view(read.model, feature)
    scores, weights = view.scores, view.weights
    per_class = scores.ndim > 1
    total = float(weights.sum())
    edges = view.bin_edges() if view.feature_type is FeatureType.CONTINUOUS else []

    def info(position: int) -> BinInfo:
        real = view.is_real([position])
        left, right = edges[position - 1] if edges and real else (None, None)
        return BinInfo(
            number=position - 1 if real else None,
            label=view.label(position),
            left=left,
            right=right,
            score=None if per_class else float(scores[position]),
            weight=float(weights[position]),
            weight_share=float(weights[position]) / total if total > 0 else 0.0,
            class_scores=scores[position].tolist() if per_class else None,
        )

    return BinList(
        session=read.info,
        feature=feature,
        feature_type=view.feature_type,
        bins=[info(position) for position in range(1, view.real_bin_count + 1)],
        missing=info(0),
        unseen=info(view.unseen_position),
        pair_terms_using_feature=list(interaction_names(read.model, feature)),
        classes=np.asarray(read.model.classes_).tolist() if per_class else [],
    )
