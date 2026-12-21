"""Exceptions for EBM models.

Every error that ``ebaml`` raises on purpose derives from ``EBaMlError``, so ``except EBaMlError`` catches all of them.
An error for a bad value also derives from ``ValueError``, so code that catches ``ValueError`` keeps working.
"""

import enum
from collections.abc import Collection
from typing import ClassVar, Self


class EBaMlError(Exception):
    """The base class of the errors that ``ebaml`` raises."""


class InvalidOptionError(EBaMlError, ValueError):
    """Exception raised for invalid options."""

    def __init__(self, option: str, valid_options: Collection[str]) -> None:
        """Build the error message from the invalid option and the valid ones.

        Parameters
        ----------
        option : str
            The invalid option provided.
        valid_options : Collection[str]
            The options that are valid.

        """
        message = f"Invalid option: {option}. Valid options are {valid_options}."
        super().__init__(message)

    @classmethod
    def from_enum(cls, option: str, validation_enum: type[enum.Enum]) -> Self:
        """Create an InvalidOptionError from an enum.

        Parameters
        ----------
        option : str
            The invalid option provided.
        validation_enum : type[enum.Enum]
            The enum class that defines the valid options.

        Returns
        -------
        InvalidOptionError
            An instance of InvalidOptionError with a message indicating the invalid option and the valid options.

        """
        valid_options = list(validation_enum._member_names_)
        return cls(option, valid_options)


class InvalidSettingError(EBaMlError, ValueError):
    """Exception raised when an ``EBAML_*`` environment variable holds a value that EBaMl cannot read."""

    def __init__(self, variable: str, value: str, valid_values: Collection[str] | str) -> None:
        """Build the error message from the variable, its value and what it accepts.

        Parameters
        ----------
        variable : str
            The name of the environment variable, such as ``EBAML_LOG_LEVEL``.
        value : str
            The value that the variable holds.
        valid_values : Collection[str] | str
            The values that the variable accepts, or a sentence that says what it accepts.

        """
        accepted = valid_values if isinstance(valid_values, str) else ", ".join(valid_values)
        message = f"The environment variable {variable} holds {value!r}, but it accepts {accepted}."
        super().__init__(message)


class OptionRangeError(EBaMlError, ValueError):
    """Exception raised when a number option is outside its range."""


class RecourseOptionError(EBaMlError, ValueError):
    """Exception raised when the recourse options of a counterfactual do not fit the model."""


class EBMGraphError(EBaMlError):
    """Exception raised for errors in the EBM graph processing."""


class EBMGraphSimplificationError(EBMGraphError):
    """Exception raised when an EBM graph cannot be simplified enough to fit into the max_tokens limit."""


class EBMGraphTokenLimitError(EBMGraphError):
    """Exception raised when an EBM graph exceeds the max_tokens limit even after simplification."""


class EBMGraphShapeError(EBMGraphError, ValueError):
    """Exception raised when the bins of an EBM graph do not fit the scores or the requested format."""


class GraphTextError(EBaMlError, ValueError):
    """Exception raised when the textual representation of a graph cannot be read."""


class UnsupportedModelError(EBaMlError, ValueError):
    """Exception raised when a function does not support the kind of EBM, such as one with interactions."""


class DataFileError(EBaMlError, ValueError):
    """Exception raised when a data file is empty, is neither Parquet nor UTF-8 CSV, or fails to read."""


class InvalidInstanceError(EBaMlError, ValueError):
    """Exception raised when the instance to explain lacks a value or has a value that the EBM did not see."""


class SDKUnavailableError(EBaMlError, ImportError):
    """Exception raised when the generated ``baml_sdk`` package is missing and ``ebaml`` cannot generate it.

    The message lists the steps that fix the cause. The error also derives from ``ImportError``, so code that catches
    the import error of a missing package catches it too.
    """


class MissingExtraError(EBaMlError, ImportError):
    """Exception raised when a feature needs an optional extra of ``ebaml`` that is not installed.

    The message names the extra and the command that installs it. The error also derives from ``ImportError``, so code
    that catches the import error of a missing package catches it too.
    """


class LLMRequestError(EBaMlError):
    """Exception raised when the provider of the LLM fails a request.

    The message names the cause and lists the steps that fix it. The error that the BAML runtime raised is the
    ``__cause__``.

    Attributes
    ----------
    affects_every_request: bool
        True if every request of a call fails in the same way, for example without an API key. ``describe_ebm`` then
        stops at once. If it is false, the error concerns one request, and ``describe_ebm`` describes the other
        features.

    """

    affects_every_request: ClassVar[bool] = True


class MissingAPIKeyError(LLMRequestError):
    """Exception raised when a provider needs an API key and the environment has none."""


class APIKeyRejectedError(LLMRequestError):
    """Exception raised when a provider answers a request with "unauthorized" or "forbidden"."""


class RateLimitedError(LLMRequestError):
    """Exception raised when a provider limits the rate of the requests, after the retries.

    The other requests of a call can still succeed, so the error concerns one request only.
    """

    affects_every_request: ClassVar[bool] = False


class LLMReplyError(LLMRequestError):
    """Exception raised when a reply of the LLM stays cut off by ``max_tokens`` after the retries, or does not parse.

    ``describe_ebm`` raises it in place of the error of the BAML runtime, which is the ``__cause__``. The error concerns
    the reply of one graph only.
    """

    affects_every_request: ClassVar[bool] = False


class ProviderUnreachableError(LLMRequestError):
    """Exception raised when a request does not reach the provider."""


class VisionUnsupportedError(LLMRequestError):
    """Exception raised when a call in vision or mixed mode reaches a model that reads no images.

    The model either rejects the image, or ``ModelOptions(vision=False)`` says that it reads no images. The message
    names the model and lists the steps that fix the cause. A rejected request is not retried.
    """


class VisionFallbackWarning(EBaMlError, UserWarning):  # ruff: ignore[exception-class-without-error-suffix] -- a warning class takes the suffix Warning, as UserWarning does
    """Warning emitted when a call in vision or mixed mode sends the graphs as text, because the model reads no images.

    A call emits it once, however many graphs it describes. Turn it into an error with
    ``warnings.simplefilter("error", VisionFallbackWarning)``, or pass ``vision_fallback=VisionFallback.RAISE``.
    """


class UnprovenInputWarning(EBaMlError, UserWarning):  # ruff: ignore[exception-class-without-error-suffix] -- a warning class takes the suffix Warning, as UserWarning does
    """Warning emitted when a kernel runs on a number outside the range that its proof covers.

    ``EBAML_UNPROVEN_INPUTS=warn`` allows such a run. The result then has no proof: its status is
    ``MinimalityStatus.INPUT_OUTSIDE_PROVED_RANGE``. Turn the warning into an error with
    ``warnings.simplefilter("error", UnprovenInputWarning)``.
    """


class TokenFitError(EBaMlError, ValueError):
    """Exception raised when the token weights cannot be fitted or read, for example from an empty list of samples."""


class SearchLimitError(EBaMlError):
    """Exception raised when a covering search ends at its limit with no set and no proof that no set exists."""


class EditError(EBaMlError, ValueError):
    """Exception raised when an edit of an EBM cannot run, for example an edit that needs an order on a nominal feature.

    The message names the cause and lists the steps that fix it.
    """


class SelectionError(EditError):
    """Exception raised when the bins of an edit do not exist, or the feature type does not allow the selection."""


class StaleRevisionError(EBaMlError):
    """Exception raised when the head of an edit session is not the revision that the caller expected.

    The message names the current head. The caller reads the session again and decides what to do. The session never
    retries by itself.
    """


class UnreviewedEditError(EBaMlError):
    """Exception raised when a save needs the review of an edit that nobody reviewed."""


class HistoryError(EditError):
    """Exception raised when the history of an edit session cannot be read, or does not fit the model."""
