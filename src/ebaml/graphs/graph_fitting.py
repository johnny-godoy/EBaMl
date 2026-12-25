"""Fit the text of a graph into a token budget: simplify the graph step by step, and check the text of each step.

``EBMGraph.to_text`` and ``PairGraph.to_text`` share this loop. The graph tells how to simplify itself and how to
write itself as text. The loop chooses the level of simplification, and decides between a text, a warning and an error.
"""

import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.core.custom_types import BudgetLevel
from ebaml.core.exceptions import EBMGraphSimplificationError, EBMGraphTokenLimitError

# the simplification of a graph that is too large grows by 0.1% per attempt, up to 10%
SIMPLIFICATION_STEP = 0.001
MAX_SIMPLIFICATION_STEPS = 100

# the warning points at the first frame outside the modules of the graphs, and outside the wrappers of beartype
_SKIPPED_FRAMES = (str(Path(__file__).parent), "<@beartype")


@runtime_checkable
class TokenBudget(Protocol):
    """The result of a token budget check."""

    @property
    def estimated_tokens(self) -> int:
        """The estimated number of tokens of the text."""
        ...

    @property
    def status(self) -> BudgetLevel:
        """``"ok"`` within ``max_tokens``, ``"warn"`` above it, and ``"over"`` beyond ``overbudget_percent``."""
        ...


@runtime_checkable
class BudgetCheck(Protocol):
    """A function that estimates the tokens of a text and compares them with a budget.

    ``ebaml.graphs.token_budget.check_token_budget`` is such a function.
    """

    def __call__(self, *, text: str, max_tokens: int, overbudget_percent: int) -> TokenBudget:
        """Compare the estimated tokens of ``text`` with ``max_tokens``, and with the tolerance above it."""
        ...


def auto_y_precision(scores: Sequence[float] | Sequence[Sequence[float]] | npt.NDArray[np.floating]) -> int:
    """Compute the y-axis precision that keeps at least 3 significant digits of the variation of the scores.

    Parameters
    ----------
    scores: Sequence[float] | Sequence[Sequence[float]] | npt.NDArray[np.floating]
        The scores of the graph, of every class.

    Returns
    -------
    int
        The number of decimals.

    """
    total_variation = np.max(scores) - np.min(scores)
    precision = 1
    # a flat graph has no scale to adapt to (and would never leave the loop below)
    if total_variation:
        y_fraction = total_variation / 100.0
        while y_fraction < 1:
            y_fraction *= 10
            precision += 1
    return precision


@attrs.frozen(kw_only=True)
class BudgetRequest:
    """The budget of one graph text, and the words that the warning and the errors use for the graph.

    Attributes
    ----------
    subject: str
        The graph in the warning, for example ``"The graph for feature age"``.
    detailed_subject: str
        The graph in the errors, for example ``"The graph for feature age of type continuous"``.
    max_tokens: int
        The token budget of the text.
    overbudget_percent: int
        How far above ``max_tokens`` (in percent) the estimate may go before the text is too large.
    check_budget: BudgetCheck | None
        The check of the text, or ``None`` to write the text once, at the first level, with no check.
    simplifiable: bool
        Whether a higher level can make the graph smaller.
    fix_steps: str
        The steps that make a text fit, added to the end of each error. Empty for no steps.
    max_steps: int
        The highest level of simplification.

    """

    subject: str
    detailed_subject: str
    max_tokens: int
    overbudget_percent: int
    check_budget: BudgetCheck | None
    simplifiable: bool
    fix_steps: str = ""
    max_steps: int = MAX_SIMPLIFICATION_STEPS


@attrs.frozen
class FittedText[G]:
    """The text of a graph that fits the budget, and the graph that the text renders.

    Attributes
    ----------
    text: str
        The text.
    graph: G
        The graph after the simplification.
    level: int
        The level of the simplification, ``0`` for the full graph.

    """

    text: str
    graph: G
    level: int = 0


def _error_message(request: BudgetRequest, middle: str) -> str:
    """Write an error of the budget, with the fix steps at the end.

    Returns
    -------
    str
        The message.

    """
    return f"{request.detailed_subject} {middle}{request.fix_steps}"


def fit_to_budget[G, B](
    simplified: Callable[[float], G],
    bins_of: Callable[[G], B],
    text_of: Callable[[G], str],
    request: BudgetRequest,
) -> FittedText[G]:
    """Simplify a graph step by step until its text fits the token budget.

    Level ``k`` merges the bins whose scores differ by less than ``k * SIMPLIFICATION_STEP`` of the range of the
    scores, for ``k`` from 0 up to ``request.max_steps``. A level with the same bins as the level before it
    gives the same text, so the loop skips it. The last level is always checked, so that its verdict raises the error.

    Parameters
    ----------
    simplified: Callable[[float], G]
        Gives the graph at a minimal variation, as a share of the range of the scores. A graph that cannot be
        simplified gives itself, and the loop then asks for one level only.
    bins_of: Callable[[G], B]
        Gives the bins of a graph. Two graphs with equal bins have equal texts.
    text_of: Callable[[G], str]
        Writes a graph as text.
    request: BudgetRequest
        The budget, the check and the words of the messages.

    Returns
    -------
    FittedText[G]
        The text and the graph that it renders.

    Raises
    ------
    EBMGraphTokenLimitError
        If the graph cannot be simplified and its text is far over the budget.
    EBMGraphSimplificationError
        If the text is far over the budget even at the highest level.

    """
    step = 0
    previous_bins: B | None = None
    while True:
        graph = simplified(step * SIMPLIFICATION_STEP)
        bins = bins_of(graph)
        if bins == previous_bins and step < request.max_steps:
            step += 1
            continue
        previous_bins = bins
        text = text_of(graph)
        if request.check_budget is None:
            return FittedText(text, graph)
        # estimate the number of tokens; the provider error is the real limit
        budget = request.check_budget(
            text=text,
            max_tokens=request.max_tokens,
            overbudget_percent=request.overbudget_percent,
        )
        match budget.status:
            case BudgetLevel.OK:
                return FittedText(text, graph, step)
            case BudgetLevel.WARN:
                warnings.warn(
                    f"{request.subject} is estimated at {budget.estimated_tokens} tokens,"
                    f" above the budget of {request.max_tokens}. The LLM may reject it.",
                    stacklevel=2,  # pragma: no mutate -- skip_file_prefixes sets the stack level itself
                    skip_file_prefixes=_SKIPPED_FRAMES,
                )
                return FittedText(text, graph, step)
            case _:
                # the status is "over": obviously over budget
                if not request.simplifiable:
                    msg = _error_message(
                        request,
                        f"is estimated at {budget.estimated_tokens} tokens and exceeds the token budget of"
                        f" {request.max_tokens}.",
                    )
                    raise EBMGraphTokenLimitError(msg)
                if step >= request.max_steps:
                    msg = _error_message(
                        request,
                        f"is estimated at {budget.estimated_tokens} tokens even at a simplification level of"
                        f" {request.max_steps * SIMPLIFICATION_STEP:.0%}. This graph is too complex to be passed to the"
                        f" LLM within the token budget of {request.max_tokens} tokens.",
                    )
                    raise EBMGraphSimplificationError(msg)
        step += 1
