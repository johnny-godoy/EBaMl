"""Tests for the loop that fits the text of a graph into a token budget."""

import inspect
import warnings
from collections.abc import Callable

import attrs
import pytest

from ebaml.core.exceptions import EBMGraphSimplificationError, EBMGraphTokenLimitError
from ebaml.graphs.graph_fitting import (
    MAX_SIMPLIFICATION_STEPS,
    SIMPLIFICATION_STEP,
    BudgetCheck,
    BudgetRequest,
    FittedText,
    TokenBudget,
    fit_to_budget,
)
from ebaml.graphs.token_budget import TokenEstimator, check_token_budget
from tests.unit.ebaml.graphs.conftest import Status, budget, checker


def _request(*statuses: Status, simplifiable: bool = True, fix_steps: str = "") -> BudgetRequest:
    return BudgetRequest(
        subject="The graph",
        detailed_subject="The graph of a term",
        max_tokens=100,
        overbudget_percent=50,
        check_budget=checker(*statuses) if statuses else None,
        simplifiable=simplifiable,
        fix_steps=fix_steps,
    )


def _levels(share: float) -> int:
    # the graph is the number of the level, and its bins change every ten levels
    return round(share / SIMPLIFICATION_STEP)


def _writer(texts: list[int], prefix: str = "") -> Callable[[int], str]:
    # write the level as text, and keep the level of each text that the loop asks for
    def write(level: int) -> str:
        texts.append(level)
        return f"{prefix}{level}"

    return write


def test_the_loop_writes_the_first_level_when_there_is_no_check() -> None:
    texts: list[int] = []
    fitted = fit_to_budget(_levels, lambda level: level, _writer(texts, "text "), _request())
    assert fitted == FittedText("text 0", 0)
    assert texts == [0]


def test_the_loop_returns_the_first_level_that_fits() -> None:
    fitted = fit_to_budget(_levels, lambda level: level, str, _request("over", "over", "ok"))
    assert fitted == FittedText("2", 2, level=2)


def test_the_loop_writes_a_level_with_the_bins_of_the_level_before_it_once() -> None:
    texts: list[int] = []
    fit_to_budget(_levels, lambda level: level // 10, _writer(texts), _request("over", "ok"))
    assert texts == [0, 10]


def test_the_loop_checks_the_last_level_even_with_the_bins_of_the_level_before_it() -> None:
    texts: list[int] = []
    with pytest.raises(EBMGraphSimplificationError):
        fit_to_budget(_levels, lambda _: 0, _writer(texts), _request("over"))
    assert texts == [0, MAX_SIMPLIFICATION_STEPS]


def test_the_warning_points_at_the_caller() -> None:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fitted = fit_to_budget(_levels, lambda level: level, str, _request("warn"))
    assert fitted == FittedText("0", 0)
    assert (
        str(record[0].message) == "The graph is estimated at 10 tokens, above the budget of 100. The LLM may reject it."
    )
    assert record[0].filename == __file__


def test_a_graph_that_cannot_be_simplified_fails_with_the_fix_steps() -> None:
    with pytest.raises(EBMGraphTokenLimitError) as raised:
        fit_to_budget(_levels, lambda level: level, str, _request("over", simplifiable=False, fix_steps=" Fix it."))
    assert str(raised.value) == (
        "The graph of a term is estimated at 10 tokens and exceeds the token budget of 100. Fix it."
    )


def test_a_graph_too_large_at_every_level_fails_with_the_fix_steps() -> None:
    with pytest.raises(EBMGraphSimplificationError) as raised:
        fit_to_budget(_levels, lambda level: level, str, _request("over", fix_steps=" Fix it."))
    assert str(raised.value) == (
        "The graph of a term is estimated at 10 tokens even at a simplification level of 10%. This graph is too"
        " complex to be passed to the LLM within the token budget of 100 tokens. Fix it."
    )


def test_the_request_sets_the_highest_level() -> None:
    texts: list[int] = []
    request = attrs.evolve(_request("over"), max_steps=250)
    with pytest.raises(EBMGraphSimplificationError, match="at a simplification level of 25%"):
        fit_to_budget(_levels, lambda level: level, _writer(texts), request)
    assert texts == list(range(251))


def test_the_warning_keeps_the_level() -> None:
    with pytest.warns(UserWarning, match="above the budget"):
        fitted = fit_to_budget(_levels, lambda level: level, str, _request("over", "warn"))
    assert fitted == FittedText("1", 1, level=1)


def test_the_module_check_and_the_estimator_satisfy_the_budget_check_protocol() -> None:
    assert isinstance(check_token_budget, BudgetCheck)
    assert isinstance(TokenEstimator(), BudgetCheck)


def test_a_budget_status_satisfies_the_token_budget_protocol() -> None:
    assert isinstance(budget("ok"), TokenBudget)


def test_budget_check_protocol_takes_keyword_arguments_only() -> None:
    kinds = {name: parameter.kind for name, parameter in inspect.signature(BudgetCheck.__call__).parameters.items()}
    assert kinds == {
        "self": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "text": inspect.Parameter.KEYWORD_ONLY,
        "max_tokens": inspect.Parameter.KEYWORD_ONLY,
        "overbudget_percent": inspect.Parameter.KEYWORD_ONLY,
    }


def test_token_budget_protocol_members_are_read_only_properties() -> None:
    assert isinstance(TokenBudget.estimated_tokens, property)
    assert isinstance(TokenBudget.status, property)
