"""The conversation about one graph: its text, the three turns of its description, and the retry of a cut-off reply.

A conversation describes one ``GraphSubject``: the main effect of a feature (``MainEffect``) or a pair term
(``PairTerm``). ``describe_graph`` runs one such conversation, and ``describe_ebm`` runs one for each term. Like
``ebaml.llm.pipelines``, the module imports no ``baml_sdk``: the conversation yields the steps of
``ebaml.llm.sdk_steps``, and a driver runs them.
"""

import abc
import functools
from collections.abc import Callable, Generator, Mapping, Sequence
from typing import override

import attrs
from baml_bridge.errors import BamlError

from ebaml.core.custom_types import ExplainableBoostingModel, RenderTiming
from ebaml.core.exceptions import EBMGraphSimplificationError, VisionUnsupportedError
from ebaml.graphs.ebm_graph import EBMGraph
from ebaml.graphs.pair_graph import PairGraph, PairTextOptions
from ebaml.graphs.token_budget import TokenEstimator, check_token_budget, estimate_tokens
from ebaml.graphs.token_weights import ModelKey
from ebaml.llm.graph_views import (
    GraphView,
    ImageSettings,
    RenderedGraph,
    Rendering,
    VisionSwitch,
    feature_png,
    graph_view,
    pair_png,
    shrinks_with_text,
)
from ebaml.llm.options import GraphOptions
from ebaml.llm.provider_errors import provider_errors
from ebaml.llm.retry import ShrinkingGraphCall, call_with_shrinking_graph
from ebaml.llm.sdk_steps import CountedText, Described, LocalWork, ModelIdentity, SDKCall, SDKValue, Step


def _estimator(options: GraphOptions, model: ModelIdentity | None) -> TokenEstimator | None:
    """Get the token estimator of the learner in the options, for the model that the call uses.

    Parameters
    ----------
    options: GraphOptions
        The options of the graph. Its ``token_learner`` can be ``None``.
    model: ModelIdentity | None
        The model of the requests. ``None`` selects the default clients, which the learner does not know by name.

    Returns
    -------
    TokenEstimator | None
        The estimator of the model, or ``None`` when the options have no learner.

    """
    if options.token_learner is None:
        return None
    return options.token_learner.estimator_for(None if model is None else ModelKey(model.provider, model.model))


def render_graph(
    ebm: ExplainableBoostingModel,
    feature_index: int,
    options: GraphOptions,
    model: ModelIdentity | None,
) -> RenderedGraph[EBMGraph]:
    """Extract an EBM graph and convert it to text, with the token budget check.

    Parameters
    ----------
    ebm: ExplainableBoostingModel
        The EBM model.
    feature_index: int
        The index of the feature to convert to text.
    options: GraphOptions
        The options of ``EBMGraph.from_ebm`` and ``EBMGraph.to_text``.
    model: ModelIdentity | None
        The model of the requests. The token estimator of the learner in ``options`` depends on it.

    Returns
    -------
    RenderedGraph[EBMGraph]
        The extracted graph, the simplified graph that the text renders, and the text.

    """
    graph = EBMGraph.from_ebm(
        ebm,
        feature_index,
        options.normalization,
        use_feature_bounds=options.use_feature_bounds,
        classes=options.classes,
    )
    shown: list[EBMGraph] = []
    text = graph.to_text(
        include_description=options.include_description,
        feature_format=options.feature_format,
        x_axis_precision=options.x_axis_precision,
        y_axis_precision=options.y_axis_precision,
        confidence_bounds=options.confidence_bounds,
        confidence_level=options.confidence_level,
        max_tokens=options.max_tokens,
        overbudget_percent=options.overbudget_percent,
        check_budget=_estimator(options, model) or check_token_budget,
        on_render=shown.append,
    )
    (shown_graph,) = shown
    return RenderedGraph(extracted=graph, shown=shown_graph, text=text, draw=feature_png)


def render_pair_graph(
    ebm: ExplainableBoostingModel,
    term_name: str,
    options: GraphOptions,
    model: ModelIdentity | None,
) -> RenderedGraph[PairGraph]:
    """Extract the graph of a pair term and convert it to text, with the token budget check.

    Parameters
    ----------
    ebm: ExplainableBoostingModel
        The EBM model.
    term_name: str
        The name of the pair term, as ``"a & b"``.
    options: GraphOptions
        The options of ``PairGraph.from_ebm`` and ``PairGraph.to_text``. The budget is ``pair_max_tokens``.
    model: ModelIdentity | None
        The model of the requests. The token estimator of the learner in ``options`` depends on it.

    Returns
    -------
    RenderedGraph[PairGraph]
        The extracted graph, the simplified graph that the text renders, and the text.

    """
    graph = PairGraph.from_ebm(
        ebm,
        term_name,
        options.normalization,
        use_feature_bounds=options.use_feature_bounds,
        classes=options.classes,
    )
    shown: list[PairGraph] = []
    text = graph.to_text(
        PairTextOptions(
            include_description=options.include_description,
            x_axis_precision=options.x_axis_precision,
            y_axis_precision=options.y_axis_precision,
            confidence_bounds=options.confidence_bounds,
            confidence_level=options.confidence_level,
            max_tokens=options.pair_max_tokens,
            overbudget_percent=options.overbudget_percent,
        ),
        check_budget=_estimator(options, model) or check_token_budget,
        on_render=shown.append,
    )
    (shown_graph,) = shown
    return RenderedGraph(extracted=graph, shown=shown_graph, text=text, draw=pair_png)


@attrs.frozen
class SubjectArguments:
    """The arguments of ``describe_graph_cot`` that depend on the subject of the conversation.

    Attributes
    ----------
    pair_term: bool
        Whether the graph is the table of a pair term.
    pair_terms: list[str]
        The pair terms of the feature of a main effect, which the description names. Empty for a pair term.

    """

    pair_term: bool
    pair_terms: list[str]


class GraphSubject(abc.ABC):
    """What one graph conversation describes: the main effect of a feature, or a pair term."""

    @abc.abstractmethod
    def label(self, ebm: ExplainableBoostingModel) -> str:
        """Name the subject in the logs and in the results.

        Parameters
        ----------
        ebm: ExplainableBoostingModel
            The EBM.

        Returns
        -------
        str
            The name of the feature, or the name of the pair term.

        """

    @abc.abstractmethod
    def render(
        self,
        ebm: ExplainableBoostingModel,
        options: GraphOptions,
        model: ModelIdentity | None,
    ) -> Rendering:
        """Extract the graph of the subject and convert it to text.

        Parameters
        ----------
        ebm: ExplainableBoostingModel
            The EBM.
        options: GraphOptions
            The options of the graph text.
        model: ModelIdentity | None
            The model of the requests, for the token estimator.

        Returns
        -------
        Rendering
            The graph and its text.

        """

    @abc.abstractmethod
    def with_budget(self, options: GraphOptions, budget: int) -> GraphOptions:
        """Set the token budget of the graph text of the subject, with no tolerance above it.

        Parameters
        ----------
        options: GraphOptions
            The options of the graph text.
        budget: int
            The token budget.

        Returns
        -------
        GraphOptions
            The options with the budget that the subject reads.

        """

    @abc.abstractmethod
    def arguments(self) -> SubjectArguments:
        """Give the arguments of ``describe_graph_cot`` that depend on the subject.

        Returns
        -------
        SubjectArguments
            Whether the graph is a pair term, and the pair terms that the description names.

        """


@attrs.frozen
class MainEffect(GraphSubject):
    """The main effect of one feature.

    Attributes
    ----------
    feature_index: int
        The index of the feature.
    pair_terms: Sequence[str]
        The pair terms of the model that hold the feature. The graph does not show them, so the description names them.

    """

    feature_index: int
    pair_terms: Sequence[str] = ()

    @override
    def label(self, ebm: ExplainableBoostingModel) -> str:
        return ebm.feature_names_in_[self.feature_index]

    @override
    def render(
        self,
        ebm: ExplainableBoostingModel,
        options: GraphOptions,
        model: ModelIdentity | None,
    ) -> Rendering:
        return render_graph(ebm, self.feature_index, options, model)

    @override
    def with_budget(self, options: GraphOptions, budget: int) -> GraphOptions:
        return attrs.evolve(options, max_tokens=budget, overbudget_percent=0)

    @override
    def arguments(self) -> SubjectArguments:
        return SubjectArguments(pair_term=False, pair_terms=list(self.pair_terms))


@attrs.frozen
class PairTerm(GraphSubject):
    """A pair term of two features.

    Attributes
    ----------
    term_name: str
        The name of the term, as ``"a & b"``.

    """

    term_name: str

    @override
    def label(self, ebm: ExplainableBoostingModel) -> str:
        return self.term_name

    @override
    def render(
        self,
        ebm: ExplainableBoostingModel,
        options: GraphOptions,
        model: ModelIdentity | None,
    ) -> Rendering:
        return render_pair_graph(ebm, self.term_name, options, model)

    @override
    def with_budget(self, options: GraphOptions, budget: int) -> GraphOptions:
        return attrs.evolve(options, pair_max_tokens=budget, overbudget_percent=0)

    @override
    def arguments(self) -> SubjectArguments:
        return SubjectArguments(pair_term=True, pair_terms=[])


def is_truncated(error: BamlError) -> bool:
    """Tell whether an LLM call failed because the reply hit the ``max_tokens`` limit.

    Parameters
    ----------
    error: BamlError
        The error raised by a ``baml_sdk`` call.

    Returns
    -------
    bool
        True for a ``FinishReasonError`` whose finish reason is ``MaxTokens``.

    """
    value = error.value
    return error.class_name == "ai.errors.FinishReasonError" and getattr(value, "finish_reason", None) == "MaxTokens"


@attrs.frozen(kw_only=True)
class GraphJob:
    """The settings that every graph of one call shares, and the graph mode that its requests share."""

    ebm: ExplainableBoostingModel
    num_sentences: int
    graph_options: GraphOptions
    prompt_options: SDKValue
    model: SDKValue
    switch: VisionSwitch
    image: ImageSettings


def _ask_for_view(
    job: GraphJob,
    subject: GraphSubject,
    graph: Rendering,
    sent: list[GraphView],
) -> Generator[Step, SDKValue, CountedText]:
    """Send the three turns of the description of one graph in the mode of the call.

    If the model rejects the image, the switch of the call raises ``VisionUnsupportedError``, or turns the call to text
    mode, and the function asks again with the text.

    Parameters
    ----------
    job: GraphJob
        The settings and the switch of the call.
    subject: GraphSubject
        The feature or the pair term of the graph.
    graph: Rendering
        The graph and its text.
    sent: list[GraphView]
        The views of the requests that succeeded. The function appends the view that it sent.

    Returns
    -------
    CountedText
        The description and its token usage.

    Yields
    ------
    Step
        The call of ``describe_graph_cot``, and after a rejected image the call with the text.

    Raises
    ------
    VisionUnsupportedError
        If the model rejects the image and the fallback is ``VisionFallback.RAISE``, or if a request with no image
        fails with this error.

    """
    view = graph_view(job.switch.next_mode(), graph, job.image)
    arguments = subject.arguments()
    try:
        with provider_errors(job.switch.model):
            counted: CountedText = yield SDKCall(
                "describe_graph_cot",
                {
                    "graph": view.text,
                    "num_sentences": job.num_sentences,
                    "opts": job.prompt_options,
                    "model": job.model,
                    "pair_terms": arguments.pair_terms,
                    "png_base64": view.png_base64,
                    "pair_term": arguments.pair_term,
                },
            )
    except VisionUnsupportedError as error:
        if view.png_base64 is None:
            # a request with no image cannot fail for its image, so the cause is elsewhere and text mode cannot help
            raise
        job.switch.fall_back(error)
        return (yield from _ask_for_view(job, subject, graph, sent))
    sent.append(view)
    return counted


def _rebuild(job: GraphJob, subject: GraphSubject, budget: int) -> Rendering:
    """Render a graph again for a smaller token budget, after a reply that ``max_tokens`` cut off.

    Parameters
    ----------
    job: GraphJob
        The settings and the switch of the call.
    subject: GraphSubject
        The feature or the pair term of the graph.
    budget: int
        The token budget of the text.

    Returns
    -------
    Rendering
        The graph with a shorter text.

    Raises
    ------
    EBMGraphSimplificationError
        If the mode of the call sends no text. A smaller text would not change the request, so the retry stops.

    """
    if not shrinks_with_text(job.switch.mode):
        msg = f'A request in "{job.switch.mode}" mode sends no graph text, so a smaller text cannot shorten it.'
        raise EBMGraphSimplificationError(msg)
    return subject.render(job.ebm, subject.with_budget(job.graph_options, budget), job.model)


def describe_graph_counted(
    job: GraphJob,
    subject: GraphSubject,
    graph: Rendering,
) -> Generator[Step, SDKValue, Described]:
    """Describe one graph with the LLM, simplifying the graph further whenever the reply is cut off by ``max_tokens``.

    A failure that the user can fix raises an ``LLMRequestError`` (see ``ebaml.llm.provider_errors``). Any other failure
    raises the ``BamlError`` of the LLM call. A reply cut off by ``max_tokens`` is retried first, as
    ``ebaml.llm.retry.call_with_shrinking_graph`` says. A model that rejects the image raises
    ``VisionUnsupportedError``, or the call turns to text mode, as ``GraphOptions.vision_fallback`` says.

    Parameters
    ----------
    job: GraphJob
        The EBM, the number of sentences, the options of the graph text (a retry changes ``max_tokens`` and
        ``overbudget_percent``), the prompt options, the model of the requests (``None`` selects the default clients),
        the switch of the graph mode and the settings of the images.
    subject: GraphSubject
        The feature or the pair term to describe.
    graph: Rendering
        The graph and its text, as made by ``subject.render``.

    Returns
    -------
    Described
        The description with its token usage, and the number of attempts that were cut off. The usage counts the
        attempt that succeeded only.

    Yields
    ------
    Step
        The calls of ``describe_graph_cot``.

    """
    truncated: list[BamlError] = []
    graph_options = job.graph_options
    estimator = _estimator(graph_options, job.model)
    estimate = estimate_tokens if estimator is None else estimator.estimate
    sent: list[GraphView] = []
    counted = yield from call_with_shrinking_graph(
        ShrinkingGraphCall(
            call=functools.partial(_ask_for_view, job, subject, sent=sent),
            graph=graph,
            error_type=BamlError,
            is_truncated=is_truncated,
            estimate_tokens=lambda rendered: estimate(rendered.text),
            rebuild=lambda budget: _rebuild(job, subject, budget),
            on_truncated=truncated.append,
            label=subject.label(job.ebm),
        ),
    )
    # the last view is the one of the successful attempt; a request with an image teaches the text weights nothing
    last = sent[-1]
    if graph_options.token_learner is not None and last.png_base64 is None and last.text is not None:
        graph_options.token_learner.observe(counted.usage.samples, last.text)
    return Described(counted, len(truncated))


type GraphPipeline = Generator[Step, SDKValue, Described]


def _render_all(job: GraphJob, subjects: Sequence[GraphSubject]) -> list[Rendering]:
    """Render the graph of each subject.

    Parameters
    ----------
    job: GraphJob
        The EBM, the options of the graphs and the model of the requests.
    subjects: Sequence[GraphSubject]
        The features and the pair terms.

    Returns
    -------
    list[Rendering]
        The graph and its text, for each subject in order.

    """
    return [subject.render(job.ebm, job.graph_options, job.model) for subject in subjects]


def _render_before_requests(
    job: GraphJob,
    subjects: Sequence[GraphSubject],
) -> Generator[Step, SDKValue, list[GraphPipeline]]:
    """Render every graph before the first request, and make the conversation of each graph.

    Parameters
    ----------
    job: GraphJob
        The settings of the call.
    subjects: Sequence[GraphSubject]
        The features and the pair terms.

    Returns
    -------
    list[GraphPipeline]
        The conversation of each graph, with its text ready.

    Yields
    ------
    Step
        The rendering of every graph, as one ``LocalWork``, so that the async driver runs it outside the event loop.

    """
    graphs: list[Rendering] = yield LocalWork("render_graphs", functools.partial(_render_all, job, subjects))
    return [describe_graph_counted(job, subject, graph) for subject, graph in zip(subjects, graphs, strict=True)]


def _render_then_describe(job: GraphJob, subject: GraphSubject) -> Generator[Step, SDKValue, Described]:
    """Render one graph, and describe it.

    Parameters
    ----------
    job: GraphJob
        The settings of the call.
    subject: GraphSubject
        The feature or the pair term.

    Returns
    -------
    Described
        The description of the graph, as ``describe_graph_counted`` returns it.

    Yields
    ------
    Step
        The rendering of the graph as a ``LocalWork``, and then the calls of its description.

    """
    render = functools.partial(subject.render, job.ebm, job.graph_options, job.model)
    graph: Rendering = yield LocalWork("render_graph", render)
    return (yield from describe_graph_counted(job, subject, graph))


def _render_with_requests(
    job: GraphJob,
    subjects: Sequence[GraphSubject],
) -> Generator[Step, SDKValue, list[GraphPipeline]]:
    """Make the conversation of each graph, each of which renders its graph first.

    Parameters
    ----------
    job: GraphJob
        The settings that the conversations share.
    subjects: Sequence[GraphSubject]
        What each conversation describes.

    Returns
    -------
    list[GraphPipeline]
        The conversation of each graph.

    Yields
    ------
    Step
        Nothing: this schedule renders no graph before the requests.

    """
    yield from ()
    return [_render_then_describe(job, subject) for subject in subjects]


# How describe_ebm renders its graphs, for each RenderTiming. A new timing is a new function and a new row.
_SCHEDULES: Mapping[
    RenderTiming,
    Callable[[GraphJob, Sequence[GraphSubject]], Generator[Step, SDKValue, list[GraphPipeline]]],
] = {
    RenderTiming.BEFORE_REQUESTS: _render_before_requests,
    RenderTiming.WITH_REQUESTS: _render_with_requests,
}


def graph_pipelines(
    timing: RenderTiming,
    job: GraphJob,
    subjects: Sequence[GraphSubject],
) -> Generator[Step, SDKValue, list[GraphPipeline]]:
    """Make the conversation of each graph of ``describe_ebm``, with the graphs rendered at the chosen time.

    Parameters
    ----------
    timing: RenderTiming
        When the graphs are rendered.
    job: GraphJob
        The settings of the call.
    subjects: Sequence[GraphSubject]
        The features and the pair terms.

    Returns
    -------
    Generator[Step, SDKValue, list[GraphPipeline]]
        The pipeline that yields the rendering steps that come before the requests, and returns the conversations.

    """
    return _SCHEDULES[timing](job, subjects)
