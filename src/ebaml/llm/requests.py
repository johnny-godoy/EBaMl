"""The requests of the functions in ``ebaml.llm.descriptors``.

Each function takes one request. A request holds the model, the settings of the call and the option sets, so that a
function has one parameter and a call names each value. A default of a field is the default of the function that reads
it. Every option field is keyword-only, because an option set has no natural place in a positional list.
"""

from collections.abc import Mapping

import attrs

from ebaml.core.custom_types import ExplainableBoostingModel, FeatureValue, RenderTiming
from ebaml.core.settings import read_settings
from ebaml.llm.options import GraphOptions, ModelOptions, PromptOptions
from ebaml.local.audience import Audience
from ebaml.local.costs import CostStrategy, UnitCost
from ebaml.local.fact_types import LocalOptions


@attrs.frozen
class _EBMRequest:
    """The fields that every request has.

    Attributes
    ----------
    ebm: ExplainableBoostingModel
        The EBM.
    prompt: PromptOptions
        The descriptions that the prompts use.
    model: ModelOptions | str | None
        The LLM of the call, as ``ModelOptions`` or the ``"provider/model"`` shorthand. ``None`` selects OpenRouter's
        ``openrouter/free``. EBaMl sends every request of the call to this model.

    """

    ebm: ExplainableBoostingModel
    prompt: PromptOptions = attrs.field(factory=PromptOptions, kw_only=True)
    model: ModelOptions | str | None = attrs.field(default=None, kw_only=True)


@attrs.frozen
class _GraphRequest(_EBMRequest):
    """The fields of a request that describes graphs.

    Attributes
    ----------
    graph: GraphOptions
        The options of the graph text and the graph mode. The graph of a feature and the graph of a pair term read it.

    """

    graph: GraphOptions = attrs.field(factory=GraphOptions, kw_only=True)


@attrs.frozen
class DescribeGraphRequest(_GraphRequest):
    """The input of ``describe_graph``.

    Attributes
    ----------
    feature_index: int
        The index of the feature to describe.
    num_sentences: int
        The desired number of sentences for the description.

    """

    feature_index: int
    num_sentences: int = 7


@attrs.frozen
class DescribePairGraphRequest(_GraphRequest):
    """The input of ``describe_pair_graph``.

    Attributes
    ----------
    term_name: str
        The name of the pair term to describe, as ``interpret`` names it in ``term_names_``: ``"a & b"``.
    num_sentences: int
        The desired number of sentences for the description.

    """

    term_name: str
    num_sentences: int = 7


def _default_max_concurrency() -> int:
    """Read ``EBAML_MAX_CONCURRENCY``.

    Returns
    -------
    int
        The most terms that ``describe_ebm`` describes at the same time. It is 8 when the variable is unset.

    """
    return read_settings().max_concurrency


def _default_progress_bar() -> bool:
    """Read ``EBAML_PROGRESS``.

    Returns
    -------
    bool
        Whether ``describe_ebm`` shows a progress bar. It is false when the variable is unset.

    """
    return read_settings().progress


@attrs.frozen
class DescribeEBMRequest(_GraphRequest):
    """The input of ``describe_ebm``.

    Attributes
    ----------
    num_sentences: int
        The desired number of sentences for the description.
    max_concurrency: int
        The maximum number of terms described at the same time. The default is ``EBAML_MAX_CONCURRENCY``, or 8.
    progress_bar: bool
        Whether to show a progress bar on the error stream: one step for each described term and one for the summary.
        Without a terminal, the bar writes one line for each step. The default is ``EBAML_PROGRESS``, or off.
    render_timing: RenderTiming
        When the graphs are rendered. ``RenderTiming.BEFORE_REQUESTS`` (the default) renders every graph first, so a
        graph that cannot fit the token budget fails before the LLM is paid. ``RenderTiming.WITH_REQUESTS`` renders each
        graph in the task of its request, so the rendering runs while the other requests wait for the LLM.
    describe_pairs: bool
        Whether to describe each pair term with a score other than zero, with one more conversation of three requests
        for each term, and a table of up to ``GraphOptions.pair_max_tokens`` tokens. If false (the default), the summary
        names the pair terms as left out. The description of each main effect names the pair terms of its feature in
        both cases.

    """

    num_sentences: int = 30
    max_concurrency: int = attrs.field(factory=_default_max_concurrency)
    progress_bar: bool = attrs.field(factory=_default_progress_bar, kw_only=True)
    render_timing: RenderTiming = attrs.field(default=RenderTiming.BEFORE_REQUESTS, kw_only=True)
    describe_pairs: bool = attrs.field(default=False, kw_only=True)


@attrs.frozen
class ExplainInstanceRequest(_EBMRequest):
    """The input of ``explain_instance``.

    The EBM is a classifier or a regressor. A model with pair terms is explained by integer programs.

    Attributes
    ----------
    instance: Mapping[str, FeatureValue]
        The value of every feature, by feature name.
    global_explanation: str
        The explanation of the whole model, computed once. For example, the output of ``describe_ebm``.
    audience: Audience | str
        Who reads the explanation: an ``Audience`` or the name of a built-in one. A layperson gets no model numbers; a
        data scientist gets scores, probabilities and confidence intervals. A subclass of ``Audience`` sets the facts
        and the instruction for any other reader.
    num_sentences: int
        The most sentences of each explanation.
    language: str
        The language of the explanations, as a name that the LLM knows (``"French"``, ``"Deutsch"``). The facts and the
        numbers stay as they are, and only the words around them change.
    local: LocalOptions
        The options of ``compute_local_facts``. For a regressor, ``decision`` sets the question about the predicted
        value that the explanations keep. The local prompts read ``expert_description`` and ``dataset_description`` of
        ``prompt``.

    """

    instance: Mapping[str, FeatureValue]
    global_explanation: str
    audience: Audience | str = "layperson"
    num_sentences: int = 5
    language: str = attrs.field(default="English", kw_only=True)
    local: LocalOptions = attrs.field(factory=LocalOptions, kw_only=True)


@attrs.frozen
class ProposeDifficultiesRequest(_EBMRequest):
    """The input of ``propose_difficulties``.

    Attributes
    ----------
    instance: Mapping[str, FeatureValue]
        The value of every feature, by feature name. The prompt shows the current value of each input.
    base: CostStrategy
        The strategy whose costs the proposed multipliers scale: ``UnitCost()`` (the default) or ``DataCost()``. The
        prompt reads ``expert_description`` and ``dataset_description`` of ``prompt``.

    """

    instance: Mapping[str, FeatureValue]
    base: CostStrategy = attrs.field(factory=UnitCost, kw_only=True)
