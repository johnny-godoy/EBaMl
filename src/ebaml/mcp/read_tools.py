"""The tools that read an EBM: its summary, its features and pair terms, and the text and the image of a graph.

Each function calls code of a lower layer and returns an attrs class. The server turns the class into JSON.
"""

import attrs
import numpy as np

from ebaml.core.custom_types import ClassLabel, FeatureType, Normalization, normalize_feature_type
from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.edit.edit_session import CURRENT, RevisionInfo
from ebaml.graphs.model_kinds import model_kind
from ebaml.graphs.model_structure import model_structure
from ebaml.graphs.terms import main_effect_features, main_term
from ebaml.llm.options import GraphOptions
from ebaml.mcp.graph_terms import graph_term
from ebaml.mcp.model_store import ModelStore


@attrs.frozen
class ModelSummary:
    """The facts about the model that an agent needs first.

    Attributes
    ----------
    kind: str
        ``BinaryClassifier``, ``MulticlassClassifier`` or ``Regressor``.
    outputs: list[str]
        The names of the outputs of the model.
    classes: list[ClassLabel]
        The class labels, in the order of the scores. The list is empty for a regressor.
    score_meaning: str
        What a score of a graph means.
    intercept: list[float]
        The intercept: one value, or one value per class for a multiclass classifier.
    feature_count: int
        The number of features that have a graph.
    pair_terms: list[str]
        The pair terms with a score, as ``"a & b"``. The graph tools read them by name.
    zero_pair_terms: list[str]
        The pair terms whose scores are all zero. They change no prediction, so the model has them in name only.
    session: RevisionInfo
        The revision that the summary reads, the head, and the number of edits that the head holds.

    """

    kind: str
    outputs: list[str]
    classes: list[ClassLabel]
    score_meaning: str
    intercept: list[float]
    feature_count: int
    pair_terms: list[str]
    zero_pair_terms: list[str]
    session: RevisionInfo


@attrs.frozen
class FeatureInfo:
    """One feature of the model."""

    name: str
    type: FeatureType
    importance: float


@attrs.frozen
class PairTermInfo:
    """One pair term of the model with a score."""

    name: str
    features: list[str]
    importance: float


@attrs.frozen
class FeatureList:
    """The features and the pair terms with a graph, the most important first, and the revision that the list reads."""

    session: RevisionInfo
    features: list[FeatureInfo]
    pair_terms: list[PairTermInfo]


def model_summary(store: ModelStore, revision: str = CURRENT) -> ModelSummary:
    """Summarize the model.

    Parameters
    ----------
    store: ModelStore
        The session.
    revision: str, default="current"
        ``original``, ``current`` or the id of a revision of the history.

    Returns
    -------
    ModelSummary
        The kind, the outputs, the intercept, the number of features, and the pair terms with and without a score.

    """
    read = store.read(revision)
    ebm = read.model
    kind = model_kind(ebm)
    structure = model_structure(ebm)
    # only a classifier has class labels; one check at the entry narrows the union of the two interpret classes
    classes: list[ClassLabel] = (
        np.asarray(ebm.classes_).tolist() if isinstance(ebm, ExplainableBoostingClassifier) else []
    )
    return ModelSummary(
        kind=type(kind).__name__,
        outputs=kind.outputs,
        classes=classes,
        score_meaning=kind.score_meaning,
        intercept=np.ravel(ebm.intercept_).astype(float).tolist(),
        feature_count=len(main_effect_features(ebm)),
        pair_terms=list(structure.scored_pair_terms()),
        zero_pair_terms=list(structure.zero_pair_terms),
        session=read.info,
    )


def list_features(store: ModelStore, revision: str = CURRENT) -> FeatureList:
    """List the features and the pair terms with a graph, the most important first.

    Parameters
    ----------
    store: ModelStore
        The session.
    revision: str, default="current"
        The revision to list. See ``model_summary``.

    Returns
    -------
    FeatureList
        The name, the type and the importance of each feature, the name, the features and the importance of each pair
        term with a score, each list sorted by importance, and the revision that the list reads.

    """
    read = store.read(revision)
    ebm = read.model
    importances = ebm.term_importances()
    features = [
        FeatureInfo(
            name=ebm.feature_names_in_[index],
            type=normalize_feature_type(ebm.feature_types_in_[index]),
            importance=float(importances[main_term(ebm, index)]),
        )
        for index in main_effect_features(ebm)
    ]
    term_names = list(ebm.term_names_)
    pair_terms = [
        PairTermInfo(
            name=name,
            features=[ebm.feature_names_in_[index] for index in ebm.term_features_[term_names.index(name)]],
            importance=float(importances[term_names.index(name)]),
        )
        for name in model_structure(ebm).scored_pair_terms()
    ]
    return FeatureList(
        read.info,
        sorted(features, key=lambda feature: feature.importance, reverse=True),
        sorted(pair_terms, key=lambda pair_term: pair_term.importance, reverse=True),
    )


def _revision_note(info: RevisionInfo, hidden_pair_terms: list[str], shown: str) -> str:
    """Write the note above a graph: the revision, and the pair terms of the feature that the graph does not show.

    Parameters
    ----------
    info: RevisionInfo
        The revision that the tool reads, the head, and the number of edits of the head.
    hidden_pair_terms: list[str]
        The pair terms with a score that hold the feature of a main effect.
    shown: str
        What the tool shows, for the sentence on the pair terms: ``"graph"`` or ``"image"``.

    Returns
    -------
    str
        One line.

    """
    note = f"Revision {info.revision}. The head is {info.head}, and it holds {info.edit_count} applied edits."
    if hidden_pair_terms:
        note += (
            f" The {shown} shows the main effect of the feature only. The feature also acts in these pair terms, which"
            f" the {shown} does not show: {', '.join(hidden_pair_terms)}."
        )
    return note


def graph_text(  # ruff: ignore[too-many-parameters] -- one argument for each option of the get_graph tool
    store: ModelStore,
    term: str,
    *,
    revision: str = CURRENT,
    normalization: Normalization | str = Normalization.NONE,
    x_axis_precision: int | None = None,
    y_axis_precision: int | None = None,
    max_tokens: int | None = None,
) -> str:
    """Write the graph of a term as text: the main effect of a feature, or the table of a pair term.

    Parameters
    ----------
    store: ModelStore
        The session.
    term: str
        A feature name, or the name of a pair term as ``"a & b"``.
    revision: str, default="current"
        ``original``, ``current`` or the id of a revision of the history.
    normalization: Normalization | str, default=Normalization.NONE
        See ``EBMGraph.from_ebm``.
    x_axis_precision: int, optional
        See ``EBMGraph.to_text``.
    y_axis_precision: int, optional
        See ``EBMGraph.to_text``.
    max_tokens: int, optional
        The token budget of the text. If not provided, a main effect gets the budget of ``GraphOptions.max_tokens`` and
        a pair term the budget of ``GraphOptions.pair_max_tokens``, because a table has many cells.

    Returns
    -------
    str
        A line that names the revision, the edits that the head holds and the pair terms that a main effect does not
        show, then the text of ``EBMGraph.to_text`` or ``PairGraph.to_text``.

    """
    read = store.read(revision)
    options = GraphOptions(
        normalization=normalization,
        x_axis_precision=x_axis_precision,
        y_axis_precision=y_axis_precision,
    )
    if max_tokens is not None:
        options = attrs.evolve(options, max_tokens=max_tokens, pair_max_tokens=max_tokens)
    found = graph_term(read.model, term)
    text = found.text(read.model, options)
    return f"{_revision_note(read.info, found.hidden_pair_terms(read.model), 'graph')}\n{text}"


@attrs.frozen
class GraphPicture:
    """The image of the graph of one term, with a note on what it shows.

    Attributes
    ----------
    note: str
        The revision that the image reads, the edits that the head holds, and the pair terms of a feature that the image
        of its main effect leaves out.
    png: bytes
        The PNG image of the graph.

    """

    note: str
    png: bytes


def graph_picture(
    store: ModelStore,
    term: str,
    *,
    revision: str = CURRENT,
    normalization: Normalization = Normalization.NONE,
) -> GraphPicture:
    """Draw the graph of a term as a PNG image, for an agent that reads images.

    Parameters
    ----------
    store: ModelStore
        The session that holds the model and its edits.
    term: str
        A feature name, or the name of a pair term as ``"a & b"``.
    revision: str, default="current"
        The revision to draw, as ``graph_text`` reads it.
    normalization: Normalization, default=Normalization.NONE
        The shift of the scores, as ``EBMGraph.from_ebm`` reads it.

    Returns
    -------
    GraphPicture
        The note and the image: the main effect of a feature with its confidence band, or the heat map of a pair term,
        with no simplification. It needs the extra ``vision``, and raises ``MissingExtraError`` without it.

    """
    read = store.read(revision)
    found = graph_term(read.model, term)
    png = found.png(read.model, normalization)
    return GraphPicture(_revision_note(read.info, found.hidden_pair_terms(read.model), "image"), png)
