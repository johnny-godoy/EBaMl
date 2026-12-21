"""Tests for the options of the descriptors."""

import inspect
from collections.abc import Callable

import attrs
import pytest
from beartype.roar import BeartypeCallHintParamViolation

from ebaml.core.custom_types import GraphMode, VisionFallback
from ebaml.core.exceptions import InvalidOptionError, OptionRangeError
from ebaml.core.settings import Settings
from ebaml.graphs.ebm_graph import EBMGraph
from ebaml.graphs.pair_graph import PairTextOptions
from ebaml.llm.options import GraphOptions, ModelOptions, PromptOptions, resolve_model
from ebaml.llm.token_learning import TokenLearner, environment_learner


def _defaults(function: Callable[..., object], names: set[str]) -> dict[str, object]:
    parameters = inspect.signature(function).parameters
    return {name: parameter.default for name, parameter in parameters.items() if name in names}


def test_graph_options_default_to_the_defaults_of_the_graph_methods() -> None:
    from_ebm = _defaults(EBMGraph.from_ebm, {"normalization", "use_feature_bounds", "classes"})
    call_options = {"token_learner", "mode", "vision_fallback", "pair_max_tokens"}
    to_text = _defaults(EBMGraph.to_text, set(attrs.fields_dict(GraphOptions)) - set(from_ebm) - call_options)
    # the token learner, the mode and the fallback are not options of a graph method: they choose how the call sends
    # the graph, and text mode with a fallback that raises sends what a call with no options sends
    assert attrs.asdict(GraphOptions(), recurse=False) == {
        **from_ebm,
        **to_text,
        "pair_max_tokens": PairTextOptions().max_tokens,
        "token_learner": None,
        "mode": GraphMode.TEXT,
        "vision_fallback": VisionFallback.RAISE,
    }


def test_graph_options_cover_the_options_of_the_graph_methods() -> None:
    to_text = set(inspect.signature(EBMGraph.to_text).parameters) - {"self", "check_budget", "on_render"}
    from_ebm = set(inspect.signature(EBMGraph.from_ebm).parameters) - {"cls", "ebm", "feature_index"}
    assert set(attrs.fields_dict(GraphOptions)) - {"token_learner", "mode", "vision_fallback", "pair_max_tokens"} == (
        to_text | from_ebm
    )


def test_graph_options_cover_the_options_of_the_text_of_a_pair_term() -> None:
    # the budget of a pair term has a name of its own, so that one options object serves both kinds of graph
    pair_options = set(attrs.fields_dict(PairTextOptions)) - {"max_tokens"}
    assert pair_options | {"pair_max_tokens"} <= set(attrs.fields_dict(GraphOptions))


def test_prompt_options_keep_the_baml_defaults() -> None:
    assert attrs.asdict(PromptOptions()) == {
        "expert_description": None,
        "graph_description": None,
        "dataset_description": None,
        "task_description": None,
    }


@pytest.mark.parametrize("options", [GraphOptions(), PromptOptions(), ModelOptions("openai", "m")])
def test_options_are_frozen(options: object) -> None:
    with pytest.raises(attrs.exceptions.FrozenInstanceError):
        options.max_tokens = 1  # type: ignore[attr-defined] -- the test sets a field of a frozen class on purpose


def test_model_options_keep_the_defaults_of_the_call() -> None:
    assert attrs.asdict(ModelOptions("openai", "gpt-5")) == {
        "provider": "openai",
        "model": "gpt-5",
        "api_key_env": None,
        "base_url": None,
        "temperature": None,
        "max_output_tokens": None,
        "headers": {},
        "max_retries": None,
        "timeout_seconds": None,
        "vision": None,
    }


def test_graph_options_take_the_members_of_the_mode_and_the_fallback() -> None:
    options = GraphOptions(mode=GraphMode.MIXED, vision_fallback=VisionFallback.TEXT)
    assert (options.mode, options.vision_fallback) == (GraphMode.MIXED, VisionFallback.TEXT)


@pytest.mark.parametrize("field", ["mode", "vision_fallback"])
def test_graph_options_reject_a_string_for_the_mode_or_the_fallback(field: str) -> None:
    with pytest.raises(BeartypeCallHintParamViolation, match=field):
        GraphOptions(**{field: "text"})  # pyrefly: ignore[bad-argument-type] -- the test passes a string on purpose


def test_model_options_do_not_share_the_default_headers() -> None:
    first, second = ModelOptions("openai", "m"), ModelOptions("openai", "m")
    assert first.headers is not second.headers


@pytest.mark.parametrize(
    ("text", "provider", "model"),
    [
        ("anthropic/claude-haiku-4-5", "anthropic", "claude-haiku-4-5"),
        ("openrouter/openrouter/free", "openrouter", "openrouter/free"),
        ("ollama/llama3.1:8b", "ollama", "llama3.1:8b"),
    ],
)
def test_parse_splits_at_the_first_slash(text: str, provider: str, model: str) -> None:
    assert ModelOptions.parse(text) == ModelOptions(provider, model)


def test_parse_passes_model_options_on() -> None:
    options = ModelOptions("openai", "m", temperature=0.2)
    assert ModelOptions.parse(options) is options


@pytest.mark.parametrize("text", ["gpt-5", "", "/gpt-5", "openai/", "/"])
def test_parse_rejects_a_string_without_provider_or_model(text: str) -> None:
    with pytest.raises(InvalidOptionError, match="provider/model"):
        ModelOptions.parse(text)


def test_model_options_reject_a_negative_temperature() -> None:
    with pytest.raises(OptionRangeError, match="temperature"):
        ModelOptions("openai", "m", temperature=-0.1)


def test_model_options_accept_a_temperature_of_zero() -> None:
    assert ModelOptions("openai", "m", temperature=0).temperature == 0


@pytest.mark.parametrize("limit", [0, -5])
def test_model_options_reject_an_output_limit_below_one(limit: int) -> None:
    with pytest.raises(OptionRangeError, match="max_output_tokens"):
        ModelOptions("openai", "m", max_output_tokens=limit)


def test_model_options_accept_an_output_limit_of_one() -> None:
    assert ModelOptions("openai", "m", max_output_tokens=1).max_output_tokens == 1


def test_model_options_reject_a_negative_retry_count() -> None:
    with pytest.raises(OptionRangeError, match="max_retries"):
        ModelOptions("openai", "m", max_retries=-1)


@pytest.mark.parametrize("retries", [0, 1, 9])
def test_model_options_accept_zero_retries_or_more(retries: int) -> None:
    assert ModelOptions("openai", "m", max_retries=retries).max_retries == retries


@pytest.mark.parametrize("seconds", [0, -3])
def test_model_options_reject_a_timeout_below_one_second(seconds: int) -> None:
    with pytest.raises(OptionRangeError, match="timeout_seconds"):
        ModelOptions("openai", "m", timeout_seconds=seconds)


def test_model_options_accept_a_timeout_of_one_second() -> None:
    assert ModelOptions("openai", "m", timeout_seconds=1).timeout_seconds == 1


# --- resolve_model: the argument, then the variables, then the default clients ---


def test_no_model_and_no_setting_select_the_default_clients() -> None:
    assert resolve_model(None, Settings()) is None


def test_a_setting_that_is_not_about_the_model_leaves_the_default_clients() -> None:
    settings = Settings(progress=True, token_learning=True, max_concurrency=2, log_level=None)
    assert resolve_model(None, settings) is None


def test_the_model_variable_chooses_the_model_of_a_call_with_no_model() -> None:
    options = resolve_model(None, Settings(model="anthropic/claude-haiku-4-5"))
    assert options == ModelOptions("anthropic", "claude-haiku-4-5")


def test_the_base_url_goes_with_the_model_variable() -> None:
    options = resolve_model(None, Settings(model="openai-generic/m", base_url="http://gateway.invalid/v1"))
    assert options == ModelOptions("openai-generic", "m", base_url="http://gateway.invalid/v1")


def test_the_base_url_alone_moves_the_default_model_to_that_address() -> None:
    options = resolve_model(None, Settings(base_url="http://gateway.invalid/v1"))
    assert options == ModelOptions("openrouter", "openrouter/free", base_url="http://gateway.invalid/v1")


@pytest.mark.parametrize("settings", [Settings(max_retries=0), Settings(timeout_seconds=30)])
def test_a_retry_or_timeout_variable_alone_runs_the_default_model_with_it(settings: Settings) -> None:
    options = resolve_model(None, settings)
    assert options is not None
    assert (options.provider, options.model, options.base_url) == ("openrouter", "openrouter/free", None)
    assert (options.max_retries, options.timeout_seconds) == (settings.max_retries, settings.timeout_seconds)


def test_a_model_of_the_call_wins_over_the_model_and_the_base_url_variables() -> None:
    settings = Settings(model="openai/other", base_url="http://gateway.invalid/v1")
    assert resolve_model("anthropic/claude-haiku-4-5", settings) == ModelOptions("anthropic", "claude-haiku-4-5")
    assert resolve_model(ModelOptions("ollama", "llama3"), settings) == ModelOptions("ollama", "llama3")


def test_the_retry_and_timeout_variables_fill_the_fields_that_the_model_leaves_unset() -> None:
    settings = Settings(max_retries=4, timeout_seconds=60)
    assert resolve_model("openai/gpt-5", settings) == ModelOptions("openai", "gpt-5", max_retries=4, timeout_seconds=60)


def test_the_retries_and_timeout_of_the_model_win_over_the_variables() -> None:
    model = ModelOptions("openai", "gpt-5", max_retries=0, timeout_seconds=5)
    assert resolve_model(model, Settings(max_retries=4, timeout_seconds=60)) == model


def test_a_retry_count_of_zero_in_the_model_is_not_unset() -> None:
    options = resolve_model(ModelOptions("openai", "gpt-5", max_retries=0), Settings(max_retries=4))
    assert options is not None
    assert options.max_retries == 0


def test_the_model_of_the_call_keeps_its_other_fields() -> None:
    model = ModelOptions("openai", "gpt-5", temperature=0.2, headers={"x": "y"}, vision=True)
    resolved = resolve_model(model, Settings(max_retries=1))
    assert resolved == attrs.evolve(model, max_retries=1)


# --- EBAML_TOKEN_LEARNING ---


def test_graph_options_have_no_learner_by_default() -> None:
    assert GraphOptions().token_learner is None


def test_the_variable_gives_graph_options_the_shared_learner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EBAML_TOKEN_LEARNING", "on")
    try:
        learner = GraphOptions().token_learner
        assert isinstance(learner, TokenLearner)
        assert learner is environment_learner()
        assert learner.learning is True
        assert GraphOptions().token_learner is learner
    finally:
        environment_learner.cache_clear()


def test_a_learner_of_the_options_wins_over_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EBAML_TOKEN_LEARNING", "on")
    own = TokenLearner()
    assert GraphOptions(token_learner=own).token_learner is own


def test_options_with_no_learner_stay_without_one_whatever_the_variable_says(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EBAML_TOKEN_LEARNING", "on")
    assert GraphOptions(token_learner=None).token_learner is None
