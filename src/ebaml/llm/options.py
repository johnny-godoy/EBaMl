"""Options of the functions in ``ebaml.llm.descriptors``.

Each class holds the settings of one part of the work: ``GraphOptions`` for the graph and its text, ``PromptOptions``
for the prompts, ``ModelOptions`` for the LLM. ``ebaml.local.LocalOptions`` holds the settings of the local facts. A
default of an option is the default of the function that reads it, so a call with no options does what the function
does alone.
"""

from collections.abc import Mapping, Sequence

import attrs

from ebaml.core.custom_types import AxisPrecision, FeatureType, GraphMode, Normalization, VisionFallback
from ebaml.core.exceptions import InvalidOptionError, OptionRangeError
from ebaml.core.settings import Settings
from ebaml.graphs.pair_graph import PAIR_MAX_TOKENS
from ebaml.llm.token_learning import TokenLearner, default_token_learner


@attrs.frozen
class GraphOptions:
    """Options of the graph text of a feature and of a pair term, the graph mode, and the token learner.

    The graph of a feature reads every option. The graph of a pair term (``PairGraph``) reads ``pair_max_tokens`` in
    place of ``max_tokens``, and ignores ``feature_format``, because the table of a pair term has one format.

    Attributes
    ----------
    normalization: Normalization | str
        See ``EBMGraph.from_ebm``.
    use_feature_bounds: bool
        See ``EBMGraph.from_ebm``.
    classes: Sequence[str] | None
        See ``EBMGraph.from_ebm``. Only a multiclass classifier accepts it.
    include_description: bool
        See ``EBMGraph.to_text``.
    feature_format: FeatureType | str | None
        See ``EBMGraph.to_text``.
    x_axis_precision: int | None
        See ``EBMGraph.to_text``.
    y_axis_precision: AxisPrecision
        See ``EBMGraph.to_text``.
    confidence_bounds: bool
        See ``EBMGraph.to_text``.
    confidence_level: float
        See ``EBMGraph.to_text``.
    max_tokens: int
        See ``EBMGraph.to_text``.
    overbudget_percent: int
        See ``EBMGraph.to_text``.
    token_learner: TokenLearner | None
        The token estimators of the budget check, and the weights that they learn from the calls. ``None`` checks the
        budget with the default weights and learns nothing. The default is ``None``, or the learner that is shared by
        the process when ``EBAML_TOKEN_LEARNING`` is on. A request with an image teaches the weights nothing.
    mode: GraphMode
        How each graph reaches the LLM. ``GraphMode.TEXT`` sends the graph text, and works with every model.
        ``GraphMode.VISION`` sends an image of the graph only, drawn with no simplification. ``GraphMode.MIXED`` sends
        the graph text and an image of the same simplified graph. An image needs the extra ``vision``.
    vision_fallback: VisionFallback
        What a call in vision or mixed mode does when the model reads no images. ``VisionFallback.RAISE`` raises
        ``VisionUnsupportedError``. ``VisionFallback.TEXT`` describes the graphs from their text and emits one
        ``VisionFallbackWarning``. Text mode ignores it.
    pair_max_tokens: int
        The token budget of the text of a pair term, as ``PairTextOptions.max_tokens``. A table has many cells, so
        its default is larger than ``max_tokens``.

    """

    normalization: Normalization | str = Normalization.NONE
    use_feature_bounds: bool = True
    classes: Sequence[str] | None = None
    include_description: bool = True
    feature_format: FeatureType | str | None = None
    x_axis_precision: int | None = None
    y_axis_precision: AxisPrecision = None
    confidence_bounds: bool = True
    confidence_level: float = 0.95
    max_tokens: int = 3000
    overbudget_percent: int = 50
    token_learner: TokenLearner | None = attrs.field(factory=default_token_learner)
    mode: GraphMode = GraphMode.TEXT
    vision_fallback: VisionFallback = VisionFallback.RAISE
    pair_max_tokens: int = PAIR_MAX_TOKENS


@attrs.frozen
class PromptOptions:
    """The descriptions that the prompts use. A value of ``None`` keeps the BAML default.

    Attributes
    ----------
    expert_description: str | None
        Who the LLM plays.
    graph_description: str | None
        What a graph is and how to read it.
    dataset_description: str | None
        What the data is about. A good description helps the LLM.
    task_description: str | None
        What the model predicts.

    """

    expert_description: str | None = None
    graph_description: str | None = None
    dataset_description: str | None = None
    task_description: str | None = None


# the model of the default clients of the BAML code, as provider/model
DEFAULT_MODEL = "openrouter/openrouter/free"


# nosemgrep: ebaml-no-object-type -- attrs passes the instance and the field; the validator reads only the value
def _check_temperature(_instance: object, _attribute: object, value: float | None) -> None:
    if value is not None and value < 0:
        msg = f"temperature must not be negative, got {value}"
        raise OptionRangeError(msg)


# nosemgrep: ebaml-no-object-type -- attrs passes the instance and the field; the validator reads only the value
def _check_max_retries(_instance: object, _attribute: object, value: int | None) -> None:
    if value is not None and value < 0:
        msg = f"max_retries must not be negative, got {value}"
        raise OptionRangeError(msg)


# nosemgrep: ebaml-no-object-type -- attrs passes the instance and the field; the validator reads only the value
def _check_timeout_seconds(_instance: object, _attribute: object, value: int | None) -> None:
    if value is not None and value < 1:
        msg = f"timeout_seconds must be at least 1, got {value}"
        raise OptionRangeError(msg)


# nosemgrep: ebaml-no-object-type -- attrs passes the instance and the field; the validator reads only the value
def _check_max_output_tokens(_instance: object, _attribute: object, value: int | None) -> None:
    if value is not None and value < 1:
        msg = f"max_output_tokens must be at least 1, got {value}"
        raise OptionRangeError(msg)


@attrs.frozen
class ModelOptions:
    """The LLM that a call uses. A field of ``None`` keeps the default of the call.

    The key of the model never sits in this class. ``api_key_env`` names the environment variable that holds it, and
    EBaMl reads the variable only when it sends a request. BAML lists the valid providers. ``describe_ebm`` and the
    other functions raise ``InvalidOptionError`` before the first paid call if BAML does not know the provider.

    Attributes
    ----------
    provider: str
        The BAML provider prefix, such as ``"openai"``, ``"anthropic"``, ``"openrouter"`` or ``"ollama"``.
    model: str
        The name of the model at the provider.
    api_key_env: str | None
        The name of the environment variable that holds the key. ``None`` selects the default variable of the provider.
    base_url: str | None
        The address of the server, for a gateway, a local server or Azure. ``None`` selects the address of the provider.
    temperature: float | None
        The sampling temperature. ``None`` selects 0.7, or 0.0 for the benchmark.
    max_output_tokens: int | None
        The most tokens of one reply. A reasoning model counts its hidden tokens in this limit. ``None`` selects
        12000, or 16000 for the first turn of a conversation and for the benchmark.
    headers: Mapping[str, str]
        Headers to add to each request.
    max_retries: int | None
        The retries of a failed request, after the first attempt. A rejected request, such as a refused key, is never
        retried. ``None`` selects ``EBAML_MAX_RETRIES``, or 2.
    timeout_seconds: int | None
        The time in seconds that one attempt of a request may take. ``None`` selects ``EBAML_TIMEOUT_SECONDS``, or the
        timeout of the BAML client.
    vision: bool | None
        Whether the model reads images. ``False`` applies ``GraphOptions.vision_fallback`` before any request of a call
        in vision or mixed mode. ``True`` and ``None`` send the image, and a model that rejects it raises
        ``VisionUnsupportedError`` or falls back to text, as ``vision_fallback`` says.

    """

    provider: str
    model: str
    api_key_env: str | None = None
    base_url: str | None = None
    temperature: float | None = attrs.field(default=None, validator=_check_temperature)
    max_output_tokens: int | None = attrs.field(default=None, validator=_check_max_output_tokens)
    headers: Mapping[str, str] = attrs.field(factory=dict)
    max_retries: int | None = attrs.field(default=None, validator=_check_max_retries)
    timeout_seconds: int | None = attrs.field(default=None, validator=_check_timeout_seconds)
    vision: bool | None = None

    @classmethod
    def parse(cls, value: "ModelOptions | str") -> "ModelOptions":
        """Read the ``"provider/model"`` shorthand, or pass a ``ModelOptions`` on.

        The string splits at the first ``/`` only, so ``"openrouter/openrouter/free"`` is the provider ``openrouter``
        with the model ``openrouter/free``.

        Parameters
        ----------
        value: ModelOptions | str
            The options, or the shorthand.

        Returns
        -------
        ModelOptions
            The options.

        Raises
        ------
        InvalidOptionError
            If the string has no ``/``, or its provider or model is empty.

        Examples
        --------
        >>> options = ModelOptions.parse("openrouter/openai/gpt-4o-mini")
        >>> options.provider, options.model
        ('openrouter', 'openai/gpt-4o-mini')

        """
        if isinstance(value, ModelOptions):
            return value
        provider, separator, model = value.partition("/")
        if not (separator and provider and model):
            raise InvalidOptionError(value, ["provider/model"])
        return cls(provider=provider, model=model)


def resolve_model(model: "ModelOptions | str | None", settings: Settings) -> ModelOptions | None:
    """Choose the model of a call: the argument first, then ``EBAML_MODEL``, then the default clients of the BAML code.

    ``EBAML_BASE_URL`` is the address of the model that ``EBAML_MODEL`` names. ``EBAML_MAX_RETRIES`` and
    ``EBAML_TIMEOUT_SECONDS`` fill each field that the model leaves as ``None``. If one of the four variables is set
    and the call names no model, the call uses ``DEFAULT_MODEL`` with those values. The default clients of the BAML
    code have no setting for them.

    Parameters
    ----------
    model: ModelOptions | str | None
        The model that the call names, or the ``"provider/model"`` shorthand.
    settings: Settings
        The ``EBAML_*`` settings.

    Returns
    -------
    ModelOptions | None
        The options, or ``None`` for the default clients of the BAML code.

    Examples
    --------
    >>> resolve_model(None, Settings()) is None
    True
    >>> resolve_model("openai/gpt-4o-mini", Settings(max_retries=0)).max_retries
    0

    """
    if model is None:
        if (settings.model, settings.base_url, settings.max_retries, settings.timeout_seconds) == (None,) * 4:
            return None
        options = attrs.evolve(ModelOptions.parse(settings.model or DEFAULT_MODEL), base_url=settings.base_url)
    else:
        options = ModelOptions.parse(model)
    return attrs.evolve(
        options,
        max_retries=settings.max_retries if options.max_retries is None else options.max_retries,
        timeout_seconds=settings.timeout_seconds if options.timeout_seconds is None else options.timeout_seconds,
    )
