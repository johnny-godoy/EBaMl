"""The description of an EBM, and the partial results of ``describe_ebm`` when the request of some terms fails.

``describe_ebm`` describes the terms at the same time. The error of one term either concerns that term only, or affects
every request of the call (``LLMRequestError.affects_every_request``). ``term_error`` decides, and ``settle_outcomes``
splits the outcomes of the terms into descriptions and failures.
"""

import functools
from collections.abc import Sequence

import attrs
import structlog
from baml_bridge.errors import BamlError

from ebaml.core.exceptions import LLMReplyError, LLMRequestError
from ebaml.llm.sdk_steps import Described, TermOutcome

logger: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)

_QUOTE_CHARACTERS = 300


@attrs.frozen
class TermFailure:
    """A term whose graph description failed, and the error of its request.

    Attributes
    ----------
    term: str
        The name of the term: a feature for a main effect, or ``"a & b"`` for a pair term.
    error: LLMRequestError
        The error. It concerns this term only: an error that concerns every request stops ``describe_ebm``.

    """

    term: str
    error: LLMRequestError


@functools.singledispatch
def term_error(error: Exception) -> LLMRequestError:
    """Turn the error of one graph pipeline into the error of its term, or raise it when it stops the whole call.

    An ``LLMRequestError`` concerns one term when its class says that it does not affect every request. A
    ``BamlError`` that ``provider_errors`` does not explain is a reply that stays cut off or does not parse, so it
    concerns one term, and the function returns an ``LLMReplyError``. The function raises any other error again,
    and an ``LLMRequestError`` that affects every request, because such an error stops the whole call.

    Parameters
    ----------
    error: Exception
        The error of the pipeline. The registered functions of the ``LLMRequestError`` and the ``BamlError`` classes
        return the error of the term.

    """
    raise error


@term_error.register
def _term_error_of_request(error: LLMRequestError) -> LLMRequestError:
    if error.affects_every_request:
        raise error
    return error


@term_error.register
def _term_error_of_reply(error: BamlError) -> LLMRequestError:
    reply_error = LLMReplyError(
        "The reply of the LLM for one graph was cut off by max_tokens after the retries, or did not parse.\n"
        f"The BAML runtime said: {str(error)[:_QUOTE_CHARACTERS]}\n"
        "To fix it:\n"
        '  1. Raise max_output_tokens, for example model=ModelOptions("provider", "model", max_output_tokens=4000).\n'
        "  2. Lower max_tokens in GraphOptions, so that the graph text and the reply are shorter.\n"
        "  3. Run the call again, or choose another model, if the reply did not parse.",
    )
    reply_error.__cause__ = error
    return reply_error


@attrs.frozen
class SettledOutcomes:
    """The descriptions of the terms that succeeded, by label, and the terms that failed, in order."""

    described: dict[str, Described]
    failed_terms: list[TermFailure]

    def graph_descriptions(self) -> str:
        """Join the descriptions for the summary prompt.

        Returns
        -------
        str
            One paragraph for each term that succeeded: its label and its description.

        """
        return "\n\n".join(f"{name}: {item.counted.text}" for name, item in self.described.items())


def settle_outcomes(term_labels: Sequence[str], outcomes: Sequence[TermOutcome]) -> SettledOutcomes:
    """Split the outcomes of the graphs into descriptions and failures, and log the failures.

    If every term failed, the summary has nothing to cover, so the function raises the error of the first term.

    Parameters
    ----------
    term_labels: Sequence[str]
        The label of each term, in the order of the outcomes.
    outcomes: Sequence[TermOutcome]
        The outcome of the graph of each term.

    Returns
    -------
    SettledOutcomes
        The descriptions and the failures.

    """
    pairs = list(zip(term_labels, outcomes, strict=True))
    described = {name: outcome.described for name, outcome in pairs if outcome.described is not None}
    failed = [TermFailure(name, outcome.error) for name, outcome in pairs if outcome.error is not None]
    if failed and not described:
        raise failed[0].error
    if failed:
        logger.warning("terms_failed", terms=[failure.term for failure in failed])
    return SettledOutcomes(described, failed)


@attrs.frozen
class EBMDescription:
    """The description of an EBM, and the parts of the model that it leaves out.

    A reader of ``text`` learns from the text itself what the description leaves out: the features without a described
    term, the pair terms that it does not describe, and the terms whose description failed. A program reads the
    features and the failures from the two lists, with no need to parse a log or the text.

    Attributes
    ----------
    text: str
        The description. Pass it as ``global_explanation`` to ``explain_instance``.
    skipped_features: list[str]
        The names of the features that no described term holds, because ``exclude`` or ``remove_terms`` left them
        without a main effect. The description has no graph for them.
    failed_terms: list[TermFailure]
        The features and pair terms whose graph description failed, each with its error, in the order of the
        description. The summary names them and does not cover them. The list is empty when every graph description
        succeeded.

    """

    text: str
    skipped_features: list[str]
    failed_terms: list[TermFailure] = attrs.field(factory=list, kw_only=True)
