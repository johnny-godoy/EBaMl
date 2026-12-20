"""The terms whose graph an MCP tool reads, draws or describes: the main effect of a feature, or a pair term.

A tool takes the name of a term, as ``interpret`` writes it in ``term_names_``: a feature name, or ``"a & b"`` for a
pair term. ``graph_term`` finds the term in the model of the revision that the tool reads, and the tool then calls the
methods of the term, so that no tool tests the kind of the term.
"""

import abc
from typing import override

import attrs

from ebaml.core.custom_types import ExplainableBoostingModel, Normalization
from ebaml.core.exceptions import InvalidInstanceError
from ebaml.graphs.ebm_graph import EBMGraph
from ebaml.graphs.model_structure import model_structure
from ebaml.graphs.pair_graph import PairGraph
from ebaml.llm.async_descriptors import describe_graph_async, describe_pair_graph_async
from ebaml.llm.graph_conversation import render_graph, render_pair_graph
from ebaml.llm.graph_views import ImageSettings, feature_png, pair_png
from ebaml.llm.model_parts import pair_terms_of_feature
from ebaml.llm.options import GraphOptions, ModelOptions
from ebaml.llm.requests import DescribeGraphRequest, DescribePairGraphRequest


class GraphTerm(abc.ABC):
    """A term of the model with a graph of its own: the main effect of a feature, or a pair term."""

    @abc.abstractmethod
    def text(self, ebm: ExplainableBoostingModel, options: GraphOptions) -> str:
        """Write the graph of the term as text.

        Parameters
        ----------
        ebm: ExplainableBoostingModel
            The model of the revision that the tool reads.
        options: GraphOptions
            The options of the text. A main effect reads ``max_tokens``, and a pair term reads ``pair_max_tokens``.

        Returns
        -------
        str
            The text of ``EBMGraph.to_text`` or ``PairGraph.to_text``.

        """

    @abc.abstractmethod
    def png(self, ebm: ExplainableBoostingModel, normalization: Normalization) -> bytes:
        """Draw the graph of the term, with no simplification.

        Parameters
        ----------
        ebm: ExplainableBoostingModel
            The model of the revision that the tool reads.
        normalization: Normalization
            The shift of the scores.

        Returns
        -------
        bytes
            The PNG image: a graph with its confidence band for a main effect, a heat map for a pair term. It needs the
            extra ``vision``.

        """

    @abc.abstractmethod
    def hidden_pair_terms(self, ebm: ExplainableBoostingModel) -> list[str]:
        """Name the pair terms with a score that act on the features of the term, and that the graph does not show.

        Parameters
        ----------
        ebm: ExplainableBoostingModel
            The model of the revision that the tool reads.

        Returns
        -------
        list[str]
            The pair terms that hold the feature of a main effect. A pair term shows itself, so its list is empty.

        """

    @abc.abstractmethod
    async def describe(self, ebm: ExplainableBoostingModel, llm: ModelOptions, graph: GraphOptions) -> str:
        """Ask the LLM to describe the graph of the term.

        Parameters
        ----------
        ebm: ExplainableBoostingModel
            The model of the revision that the tool reads.
        llm: ModelOptions
            The LLM.
        graph: GraphOptions
            The options of the graph, with the mode and the fallback.

        Returns
        -------
        str
            The output of ``describe_graph`` or ``describe_pair_graph``.

        """


@attrs.frozen
class FeatureTerm(GraphTerm):
    """The main effect of one feature.

    Attributes
    ----------
    feature_index: int
        The index of the feature in ``feature_names_in_``.

    """

    feature_index: int

    @override
    def text(self, ebm: ExplainableBoostingModel, options: GraphOptions) -> str:
        return render_graph(ebm, self.feature_index, options, None).text

    @override
    def png(self, ebm: ExplainableBoostingModel, normalization: Normalization) -> bytes:
        graph = EBMGraph.from_ebm(ebm, self.feature_index, normalization)
        return feature_png(graph, ImageSettings.from_options(ebm, GraphOptions()))

    @override
    def hidden_pair_terms(self, ebm: ExplainableBoostingModel) -> list[str]:
        return pair_terms_of_feature(ebm, self.feature_index, model_structure(ebm).scored_pair_terms())

    @override
    async def describe(self, ebm: ExplainableBoostingModel, llm: ModelOptions, graph: GraphOptions) -> str:
        return await describe_graph_async(DescribeGraphRequest(ebm, self.feature_index, graph=graph, model=llm))


@attrs.frozen
class PairTermGraph(GraphTerm):
    """A pair term of two features.

    Attributes
    ----------
    term_name: str
        The name of the term, as ``"a & b"``.

    """

    term_name: str

    @override
    def text(self, ebm: ExplainableBoostingModel, options: GraphOptions) -> str:
        return render_pair_graph(ebm, self.term_name, options, None).text

    @override
    def png(self, ebm: ExplainableBoostingModel, normalization: Normalization) -> bytes:
        graph = PairGraph.from_ebm(ebm, self.term_name, normalization)
        return pair_png(graph, ImageSettings.from_options(ebm, GraphOptions()))

    @override
    def hidden_pair_terms(self, ebm: ExplainableBoostingModel) -> list[str]:
        return []

    @override
    async def describe(self, ebm: ExplainableBoostingModel, llm: ModelOptions, graph: GraphOptions) -> str:
        return await describe_pair_graph_async(DescribePairGraphRequest(ebm, self.term_name, graph=graph, model=llm))


def graph_term(ebm: ExplainableBoostingModel, term: str) -> GraphTerm:
    """Find a term of the model by its name, where the name enters ebaml.

    Parameters
    ----------
    ebm: ExplainableBoostingModel
        The model of the revision that the tool reads. An edit can remove a pair term, so the revision decides.
    term: str
        A feature name, or the name of a pair term as ``"a & b"``.

    Returns
    -------
    GraphTerm
        The main effect of the feature, or the pair term.

    Raises
    ------
    InvalidInstanceError
        If the model has no feature and no pair term of this name. The message lists both.

    """
    # a term of three or more features fails here, before the lookup
    structure = model_structure(ebm)
    pair_names = [*structure.scored_pair_terms(), *structure.zero_pair_terms]
    features = list(ebm.feature_names_in_)
    if term in features:
        return FeatureTerm(features.index(term))
    if term in pair_names:
        return PairTermGraph(term)
    msg = (
        f"The model has no feature or pair term {term!r}. The features are {features}, and the pair terms are"
        f" {pair_names}."
    )
    raise InvalidInstanceError(msg)
