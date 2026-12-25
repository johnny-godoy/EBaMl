"""The pipelines of the LLM calls: one implementation for the sync and the async forms.

Each pipeline is a generator that yields the steps of ``ebaml.llm.sdk_steps``. A driver runs each step, then sends
the reply into the generator, or throws the error of the step into it. ``ebaml.llm.drivers`` holds the sync and the
async driver. The graph rendering, the shrinking retry, the
vision fallback, the provider errors and the facts live here once, so a fix reaches both forms.

The module imports no ``baml_sdk``. The classes of ``baml_sdk`` that a pipeline builds reach it in ``SDKTypes``, and
the replies reach it through ``send``. So a unit test drives a pipeline with plain replies.
"""

import functools
from collections.abc import Generator, Sequence

import attrs
import structlog
from baml_bridge.errors import BamlError

from ebaml.core.custom_types import ExplainableBoostingModel
from ebaml.core.exceptions import (
    InvalidOptionError,
)
from ebaml.core.settings import read_settings
from ebaml.graphs.model_structure import model_structure
from ebaml.graphs.terms import main_effect_features
from ebaml.llm.difficulties import DifficultyProposal, features_text, read_proposal
from ebaml.llm.ebm_description import EBMDescription, settle_outcomes, term_error
from ebaml.llm.graph_conversation import (
    GraphJob,
    GraphSubject,
    MainEffect,
    PairTerm,
    describe_graph_counted,
    graph_pipelines,
)
from ebaml.llm.graph_views import ImageSettings, VisionSwitch
from ebaml.llm.model_parts import (
    feature_importances_text,
    features_of_terms,
    features_without_graph,
    omitted_pair_terms,
    pair_terms_of_feature,
)
from ebaml.llm.options import ModelOptions, PromptOptions, resolve_model
from ebaml.llm.progress_bars import progress
from ebaml.llm.provider_errors import provider_errors
from ebaml.llm.requests import (
    DescribeEBMRequest,
    DescribeGraphRequest,
    DescribePairGraphRequest,
    ExplainInstanceRequest,
    ProposeDifficultiesRequest,
)
from ebaml.llm.sdk_steps import (
    FanOut,
    LocalWork,
    SDKCall,
    SDKTypes,
    SDKValue,
    Step,
    TermOutcome,
    TokenCounts,
)
from ebaml.llm.text_revision import TextCheck, Wording, revise_text_pipeline
from ebaml.llm.token_learning import RequestSample
from ebaml.local.audience import resolve_audience
from ebaml.local.fact_text import facts_to_texts
from ebaml.local.fact_types import Change, LocalFacts
from ebaml.local.facts import compute_local_facts

logger: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)

GRAPH_SENTENCES = 7


def prompt_options_pipeline(prompt: PromptOptions) -> Generator[Step, SDKValue, SDKValue]:
    """Build the BAML prompt options from the prompt options, falling back to the BAML defaults.

    Parameters
    ----------
    prompt: PromptOptions
        The descriptions to use. A description that is ``None`` keeps the BAML default.

    Returns
    -------
    SDKValue
        The ``baml_sdk.GraphPromptOptions`` of the BAML LLM client.

    Yields
    ------
    Step
        The call that reads the BAML defaults.

    """
    options = yield SDKCall("default_graph_options", {})
    descriptions = {
        "expert_description": prompt.expert_description,
        "graph_description": prompt.graph_description,
        "dataset_description": prompt.dataset_description,
        "task_description": prompt.task_description,
    }
    overrides = {name: value for name, value in descriptions.items() if value is not None}
    return options.model_copy(update=overrides)


def model_spec_pipeline(
    model: ModelOptions | str | None,
    types: SDKTypes,
) -> Generator[Step, SDKValue, SDKValue]:
    """Build the BAML model spec from the model options, and check that BAML knows the provider.

    The check builds the client and discards it. It sends no request, so it runs before the first paid call.

    Parameters
    ----------
    model: ModelOptions | str | None
        The model, or the ``"provider/model"`` shorthand. ``None`` selects ``EBAML_MODEL`` (``resolve_model``), or the
        default clients of the BAML code.
    types: SDKTypes
        The classes of ``baml_sdk``.

    Returns
    -------
    SDKValue
        The ``baml_sdk.ModelSpec`` to pass as ``model`` to the BAML functions, or ``None`` for the default clients.

    Yields
    ------
    Step
        The call that checks the model, and after a rejection the call that lists the providers.

    Raises
    ------
    InvalidOptionError
        If BAML does not know the provider.
    BamlError
        If the check fails for another reason.

    """
    options = resolve_model(model, read_settings())
    if options is None:
        return None
    spec = types.model_spec(
        provider=options.provider,
        model=options.model,
        api_key_env=options.api_key_env,
        base_url=options.base_url,
        temperature=options.temperature,
        max_output_tokens=options.max_output_tokens,
        headers=dict(options.headers) or None,
        max_retries=options.max_retries,
        timeout_seconds=options.timeout_seconds,
    )
    try:
        yield SDKCall("check_model", {"spec": spec})
    except BamlError as error:
        if error.class_name != "baml.errors.InvalidArgument":
            raise
        providers = yield SDKCall("supported_providers", {})
        raise InvalidOptionError(options.provider, providers) from error
    return spec


def log_usage(what: str, usage: TokenCounts, *, truncated_attempts: int) -> None:
    """Log the token usage reported by the LLM provider.

    The usage leaves out the attempts that were cut off by ``max_tokens``, because the provider error carries no token
    count. ``truncated_attempts`` tells how many attempts the usage leaves out, so the usage is a lower bound.

    Parameters
    ----------
    what: str
        A label identifying the call in the log message.
    usage: TokenCounts
        The token usage of the replies.
    truncated_attempts: int
        The number of attempts that were cut off, and that the usage does not count.

    """
    logger.info(
        "usage",
        what=what,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        truncated_attempts=truncated_attempts,
    )


@attrs.frozen
class _TokenTotals:
    """The tokens of several replies, added up."""

    input_tokens: int
    output_tokens: int


def _describe_subject_pipeline(
    request: DescribeGraphRequest | DescribePairGraphRequest,
    subject: GraphSubject,
    types: SDKTypes,
) -> Generator[Step, SDKValue, str]:
    """Describe the graph of one subject: the shared steps of ``describe_graph`` and ``describe_pair_graph``.

    Parameters
    ----------
    request: DescribeGraphRequest | DescribePairGraphRequest
        The EBM, the number of sentences, the options of the graph, the prompts and the model.
    subject: GraphSubject
        The feature or the pair term to describe.
    types: SDKTypes
        The classes of ``baml_sdk``.

    Returns
    -------
    str
        The description of the graph.

    Yields
    ------
    Step
        The calls of the description.

    """
    ebm = request.ebm
    model_spec = yield from model_spec_pipeline(request.model, types)
    switch = VisionSwitch.for_call(request.graph, request.model)
    rendered = subject.render(ebm, request.graph, model_spec)
    prompt_options = yield from prompt_options_pipeline(request.prompt)
    job = GraphJob(
        ebm=ebm,
        num_sentences=request.num_sentences,
        graph_options=request.graph,
        prompt_options=prompt_options,
        model=model_spec,
        switch=switch,
        image=ImageSettings.from_options(ebm, request.graph),
    )
    described = yield from describe_graph_counted(job, subject, rendered)
    log_usage(
        f"describe_graph({subject.label(ebm)})",
        described.counted.usage,
        truncated_attempts=described.truncated_attempts,
    )
    return described.counted.text


def describe_graph_pipeline(request: DescribeGraphRequest, types: SDKTypes) -> Generator[Step, SDKValue, str]:
    """Describe the graph of a feature: the pipeline of ``describe_graph`` and its async form.

    Parameters
    ----------
    request: DescribeGraphRequest
        The EBM, the index of the feature, the number of sentences, the options of the graph, the prompts and the model.
    types: SDKTypes
        The classes of ``baml_sdk``.

    Returns
    -------
    str
        The description of the graph.

    Yields
    ------
    Step
        The calls of the description.

    """
    ebm = request.ebm
    # a term of three or more features fails here, before any request to the LLM
    pair_terms = model_structure(ebm).scored_pair_terms()
    feature_index = request.feature_index
    subject = MainEffect(feature_index, pair_terms_of_feature(ebm, feature_index, pair_terms))
    return (yield from _describe_subject_pipeline(request, subject, types))


def describe_pair_graph_pipeline(
    request: DescribePairGraphRequest,
    types: SDKTypes,
) -> Generator[Step, SDKValue, str]:
    """Describe the graph of a pair term: the pipeline of ``describe_pair_graph`` and its async form.

    Parameters
    ----------
    request: DescribePairGraphRequest
        The EBM, the name of the pair term, the number of sentences, the options of the graph, the prompts and the
        model.
    types: SDKTypes
        The classes of ``baml_sdk``.

    Returns
    -------
    str
        The description of the pair term.

    Yields
    ------
    Step
        The checks of the model and the three turns of the description.

    """
    # a term of three or more features fails here, and a name that is not a pair term fails when the graph renders,
    # both before any request to the LLM
    model_structure(request.ebm)
    return (yield from _describe_subject_pipeline(request, PairTerm(request.term_name), types))


@attrs.frozen
class _DescribedParts:
    """The terms that ``describe_ebm`` describes, and the parts of the model that it names as left out."""

    subjects: list[GraphSubject]
    labels: list[str]
    importances: str
    omitted_terms: list[str]
    omitted_features: list[str]


def _described_parts(ebm: ExplainableBoostingModel, *, describe_pairs: bool) -> _DescribedParts:
    """Choose the terms that ``describe_ebm`` describes, and name the parts that it leaves out.

    Parameters
    ----------
    ebm: ExplainableBoostingModel
        The EBM.
    describe_pairs: bool
        Whether to describe the pair terms with a score other than zero.

    Returns
    -------
    _DescribedParts
        A subject for each main effect, then one for each described pair term, with their labels, their importances
        and the omitted parts.

    """
    # a term of three or more features fails here, before any request to the LLM
    structure = model_structure(ebm)
    scored = structure.scored_pair_terms()
    described_pairs = list(scored) if describe_pairs else []
    # a feature that exclude or remove_terms left without a main effect has no graph of its own
    features = main_effect_features(ebm)
    subjects: list[GraphSubject] = [
        MainEffect(feature_index, pair_terms_of_feature(ebm, feature_index, scored)) for feature_index in features
    ]
    subjects += [PairTerm(name) for name in described_pairs]
    return _DescribedParts(
        subjects=subjects,
        labels=[subject.label(ebm) for subject in subjects],
        importances=feature_importances_text(ebm, described_pairs),
        omitted_terms=omitted_pair_terms(structure, describe_pairs=describe_pairs),
        omitted_features=features_without_graph(ebm, {*features, *features_of_terms(ebm, described_pairs)}),
    )


def describe_ebm_pipeline(request: DescribeEBMRequest, types: SDKTypes) -> Generator[Step, SDKValue, EBMDescription]:
    """Describe an EBM: the pipeline of ``describe_ebm`` and its async form.

    Parameters
    ----------
    request: DescribeEBMRequest
        The EBM, the number of sentences, the number of terms described at the same time, the progress bar, the
        options of the graph, the prompts and the model.
    types: SDKTypes
        The classes of ``baml_sdk``.

    Returns
    -------
    EBMDescription
        The description of the EBM, and the names of the features that it leaves out.

    Yields
    ------
    Step
        The checks of the model, the ``FanOut`` of the graphs, and the call of the summary.

    """
    # Check the model before prompting the LLM the first time, so that its errors surface before any LLM call is paid
    # for. RenderTiming.BEFORE_REQUESTS also renders every graph before that call, so the errors of a graph do too.
    ebm = request.ebm
    parts = _described_parts(ebm, describe_pairs=request.describe_pairs)
    model_spec = yield from model_spec_pipeline(request.model, types)
    opts = yield from prompt_options_pipeline(request.prompt)
    job = GraphJob(
        ebm=ebm,
        num_sentences=GRAPH_SENTENCES,
        graph_options=request.graph,
        prompt_options=opts,
        model=model_spec,
        switch=VisionSwitch.for_call(request.graph, request.model),
        image=ImageSettings.from_options(ebm, request.graph),
    )
    # RenderTiming.BEFORE_REQUESTS renders every graph here, before the first request of the LLM
    conversations = yield from graph_pipelines(request.render_timing, job, parts.subjects)

    with progress(len(parts.subjects) + 1, "describe_ebm", enabled=request.progress_bar) as finish_step:
        outcomes: list[TermOutcome] = yield FanOut(
            conversations,
            request.max_concurrency,
            finish_step,
            term_error,
        )
        settled = settle_outcomes(parts.labels, outcomes)
        with provider_errors(job.switch.model):
            summary = yield SDKCall(
                "summarize_ebm",
                {
                    "feature_importances": parts.importances,
                    "graph_descriptions": settled.graph_descriptions(),
                    "num_sentences": request.num_sentences,
                    "opts": opts,
                    "model": model_spec,
                    "omitted_terms": parts.omitted_terms,
                    "omitted_features": parts.omitted_features,
                    "failed_terms": [failure.term for failure in settled.failed_terms],
                },
            )
        finish_step()
    described = list(settled.described.values())
    usage = _TokenTotals(
        input_tokens=summary.usage.input_tokens + sum(item.counted.usage.input_tokens for item in described),
        output_tokens=summary.usage.output_tokens + sum(item.counted.usage.output_tokens for item in described),
    )
    log_usage("describe_ebm", usage, truncated_attempts=sum(item.truncated_attempts for item in described))
    return EBMDescription(summary.text, parts.omitted_features, failed_terms=settled.failed_terms)


@attrs.frozen
class LocalExplanation:
    """The explanation of one prediction: three kinds of explanation in words, and the facts they come from.

    Attributes
    ----------
    counterfactual: str
        What must change for another prediction.
    sufficient_reason: str
        Which inputs settle the prediction.
    completions: str
        How certain the prediction is when only some inputs are known.
    facts: LocalFacts
        The facts of the three texts.
    added_changes: tuple[Change, ...]
        The changes that ``ebaml`` itself stated at the end of ``counterfactual``, because the LLM left out how far
        these inputs must go, also after a second request. It is empty when the LLM stated every target.

    """

    counterfactual: str
    sufficient_reason: str
    completions: str
    facts: LocalFacts
    added_changes: tuple[Change, ...] = ()


def explain_instance_pipeline(
    request: ExplainInstanceRequest,
    types: SDKTypes,
) -> Generator[Step, SDKValue, LocalExplanation]:
    """Explain one prediction: the pipeline of ``explain_instance`` and its async form.

    Parameters
    ----------
    request: ExplainInstanceRequest
        The EBM, the instance, the global explanation, the audience, the number of sentences, the language, the local
        options, the prompts and the model.
    types: SDKTypes
        The classes of ``baml_sdk``.

    Returns
    -------
    LocalExplanation
        The three explanations and the facts they come from.

    Yields
    ------
    Step
        The checks of the model, the call of the explanation, and one more call for each text that needs a revision.

    """
    audience = resolve_audience(request.audience)
    # the facts take up to a second for a large model, so the async driver computes them outside the event loop
    facts: LocalFacts = yield LocalWork(
        "compute_local_facts",
        functools.partial(compute_local_facts, request.ebm, request.instance, request.local),
    )
    texts = facts_to_texts(facts, audience)
    model_spec = yield from model_spec_pipeline(request.model, types)
    opts = yield from prompt_options_pipeline(request.prompt)
    wording = Wording(audience.guidance(), request.num_sentences, opts, request.language, model_spec)
    with provider_errors():
        result = yield SDKCall(
            "explain_local",
            {
                "global_explanation": request.global_explanation,
                "facts": types.local_fact_texts(**attrs.asdict(texts, recurse=False)),
                "audience_guidance": wording.audience_guidance,
                "num_sentences": wording.num_sentences,
                "opts": wording.opts,
                "language": wording.language,
                "model": wording.model,
            },
        )
    counterfactual_check = TextCheck(
        texts.counterfactual,
        [contribution.feature for contribution in facts.contributions],
        [plan.changes for plan in facts.counterfactuals],
        translated=request.language.casefold() != "english",
    )
    counterfactual = yield from revise_text_pipeline(result.counterfactual, counterfactual_check, wording)
    reason_check = attrs.evolve(counterfactual_check, facts=texts.sufficient_reason, plans=())
    sufficient_reason = yield from revise_text_pipeline(result.sufficient_reason, reason_check, wording)
    completions_check = attrs.evolve(reason_check, facts=texts.completions)
    completions = yield from revise_text_pipeline(result.completions, completions_check, wording)
    revised = (counterfactual, sufficient_reason, completions)
    logger.info(
        "usage",
        what="explain_instance",
        input_tokens=result.usage.input_tokens + sum(item.input_tokens for item in revised),
        output_tokens=result.usage.output_tokens + sum(item.output_tokens for item in revised),
    )
    return LocalExplanation(
        counterfactual.text,
        sufficient_reason.text,
        completions.text,
        facts,
        added_changes=counterfactual.added_changes,
    )


def propose_difficulties_pipeline(
    request: ProposeDifficultiesRequest,
    types: SDKTypes,
) -> Generator[Step, SDKValue, DifficultyProposal]:
    """Ask how hard the change of each input is: the pipeline of ``propose_difficulties`` and its async form.

    Parameters
    ----------
    request: ProposeDifficultiesRequest
        The EBM, the instance, the base cost strategy, the prompts and the model.
    types: SDKTypes
        The classes of ``baml_sdk``.

    Returns
    -------
    DifficultyProposal
        The difficulty and the reason of each input that the reply rates, and the ``ScaledCost`` that they give.

    Yields
    ------
    Step
        The checks of the model and the call of the proposal.

    """
    ebm = request.ebm
    model_structure(ebm)
    model_spec = yield from model_spec_pipeline(request.model, types)
    features = features_text(ebm, request.instance)
    opts = yield from prompt_options_pipeline(request.prompt)
    with provider_errors():
        result = yield SDKCall("propose_difficulty", {"features": features, "opts": opts, "model": model_spec})
    logger.info(
        "usage",
        what="propose_difficulties",
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
    )
    feature_names = [ebm.feature_names_in_[feature_index] for feature_index in main_effect_features(ebm)]
    return read_proposal(result.difficulties, feature_names, request.base)


def sample_graph_tokens_pipeline(
    graph: str,
    model: ModelOptions | str | None,
    prompt: PromptOptions,
    types: SDKTypes,
) -> Generator[Step, SDKValue, list[RequestSample]]:
    """Send the first turn of a graph description, and keep its token samples: the pipeline of ``sample_graph_tokens``.

    Parameters
    ----------
    graph: str
        The text of the graph.
    model: ModelOptions | str | None
        The LLM of the call. ``None`` selects the default clients.
    prompt: PromptOptions
        The descriptions that the prompt uses.
    types: SDKTypes
        The classes of ``baml_sdk``.

    Returns
    -------
    list[RequestSample]
        One sample for each request that the provider counted.

    Yields
    ------
    Step
        The checks of the model and the call of the request.

    """
    model_spec = yield from model_spec_pipeline(model, types)
    opts = yield from prompt_options_pipeline(prompt)
    with provider_errors():
        samples: list[RequestSample] = yield SDKCall(
            "sample_graph_tokens",
            {"graph": graph, "opts": opts, "model": model_spec},
        )
    return samples


def chat_with_mcp_pipeline(
    command: str,
    arguments: Sequence[str],
    model: ModelOptions | str | None,
    max_steps: int,
    types: SDKTypes,
) -> Generator[Step, SDKValue, int]:
    """Chat with an agent that reads an EBM through an MCP server: the pipeline of ``chat_with_mcp``.

    Parameters
    ----------
    command: str
        The program that starts the MCP server.
    arguments: Sequence[str]
        The arguments of the program.
    model: ModelOptions | str | None
        The LLM of the chat. ``None`` selects the default clients.
    max_steps: int
        The most rounds of tool calls for one answer.
    types: SDKTypes
        The classes of ``baml_sdk``.

    Returns
    -------
    int
        The number of questions that the chat answered.

    Yields
    ------
    Step
        The checks of the model and the call of the chat.

    """
    model_spec = yield from model_spec_pipeline(model, types)
    with provider_errors():
        answered: int = yield SDKCall(
            "chat_with_mcp",
            {"command": command, "args": list(arguments), "model": model_spec, "max_steps": max_steps},
        )
    return answered
