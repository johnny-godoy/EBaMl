"""Repair the words of a local explanation that leave out a target or show a key of the facts.

Python checks each text against the facts (``ebaml.local.text_checks``). A text with a problem gets one more request
that names what to correct. If a target is still missing after it, Python adds the computed values to the text, so the
reader always learns how far each input must go.
"""

from collections.abc import Generator, Sequence

import attrs
import structlog
from baml_bridge.errors import BamlError

from ebaml.core.exceptions import LLMRequestError
from ebaml.llm.provider_errors import provider_errors
from ebaml.llm.sdk_steps import SDKCall, SDKValue, Step
from ebaml.local.fact_types import Change
from ebaml.local.text_checks import MissingTarget, leaked_keys, missing_targets, state_targets, target_in_words

logger: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)


@attrs.frozen
class Wording:
    """How to write a text. The first request and the revision share it.

    Attributes
    ----------
    audience_guidance: str
        How to write for the reader.
    num_sentences: int
        The most sentences.
    opts: SDKValue
        The prompt options, as ``baml_sdk.GraphPromptOptions``.
    language: str
        The language.
    model: SDKValue
        The model, as ``baml_sdk.ModelSpec``, or ``None`` for the default.

    """

    audience_guidance: str
    num_sentences: int
    opts: SDKValue
    language: str
    model: SDKValue


@attrs.frozen
class TextCheck:
    """What one text must say, and must not say.

    Attributes
    ----------
    facts: str
        The JSON text of the facts of the explanation.
    feature_names: Sequence[str]
        The features of the model.
    plans: Sequence[Sequence[Change]]
        The changes of each plan that the text must state. It is empty for the other explanations.
    translated: bool
        Whether the text is in another language than English.

    """

    facts: str
    feature_names: Sequence[str]
    plans: Sequence[Sequence[Change]] = ()
    translated: bool = False

    def missing(self, text: str) -> list[MissingTarget]:
        """Find the changes whose target the text leaves out.

        Parameters
        ----------
        text: str
            The text.

        Returns
        -------
        list[MissingTarget]
            The changes.

        """
        return missing_targets(text, self.plans, translated=self.translated)

    def corrections(self, text: str) -> list[str]:
        """Write one instruction for each problem of the text.

        Parameters
        ----------
        text: str
            The text.

        Returns
        -------
        list[str]
            The instructions. It is empty for a text with no problem.

        """
        targets = [
            f"Say that the input {item.change.feature} moves from {item.change.from_value} to"
            f" {target_in_words(item.change.to_value)}, and give each number of the target."
            for item in self.missing(text)
        ]
        keys = [
            f'Say in plain words what the key "{key}" of the facts means, and leave out the key, because the reader'
            " does not see the facts."
            for key in leaked_keys(text, self.facts, self.feature_names)
        ]
        return targets + keys


@attrs.frozen
class CheckedText:
    """A text after its check.

    Attributes
    ----------
    text: str
        The text for the reader.
    added_changes: tuple[Change, ...]
        The changes that Python added at the end of the text, because the LLM left out their targets twice.
    input_tokens: int
        The tokens of the prompt of the revision, or 0 without one.
    output_tokens: int
        The tokens of the reply of the revision, or 0 without one.

    """

    text: str
    added_changes: tuple[Change, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0


def _with_targets(checked: CheckedText, check: TextCheck) -> CheckedText:
    missing = check.missing(checked.text)
    if not missing:
        return checked
    logger.warning("targets_added", features=[item.change.feature for item in missing])
    added = state_targets(missing, plan_count=len(check.plans), translated=check.translated)
    return attrs.evolve(
        checked,
        text=f"{checked.text}\n\n{added}",
        added_changes=tuple(item.change for item in missing),
    )


def revise_text_pipeline(
    text: str,
    check: TextCheck,
    wording: Wording,
) -> Generator[Step, SDKValue, CheckedText]:
    """Check a text, ask for one revision if it has a problem, and add the targets that are still missing.

    A revision that fails does not lose the explanation: the first text stays, with the missing targets added.

    Parameters
    ----------
    text: str
        The words of the LLM.
    check: TextCheck
        What the text must say.
    wording: Wording
        How to write the text.

    Returns
    -------
    CheckedText
        The text for the reader.

    Yields
    ------
    Step
        The call of the revision, if the text needs one.

    """
    corrections = check.corrections(text)
    if not corrections:
        return CheckedText(text)
    logger.info("explanation_revised", corrections=len(corrections))
    checked = CheckedText(text)
    try:
        with provider_errors():
            reply = yield SDKCall(
                "revise_local",
                {
                    "facts": check.facts,
                    "text": text,
                    "corrections": corrections,
                    "audience_guidance": wording.audience_guidance,
                    "num_sentences": wording.num_sentences,
                    "opts": wording.opts,
                    "language": wording.language,
                    "model": wording.model,
                },
            )
    except (LLMRequestError, BamlError) as error:
        logger.warning("revision_failed", error=type(error).__name__)
    else:
        # a revision can lose what the first text had, so the text with fewer problems wins
        better = len(check.corrections(reply.text)) <= len(corrections) and bool(reply.text.strip())
        checked = CheckedText(
            reply.text if better else text,
            input_tokens=reply.usage.input_tokens,
            output_tokens=reply.usage.output_tokens,
        )
    return _with_targets(checked, check)  # ruff: ignore[return-in-generator] -- the rule misses the yield in a try
