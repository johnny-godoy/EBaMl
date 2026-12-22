"""Types for EBM models, and the coercion of options to them."""

import enum
import os
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from decimal import Decimal
from typing import Any, Literal

import narwhals as nw
import numpy as np
from pandas.api.typing import NAType  # ruff: ignore[banned-api] -- pd.NA has a type of its own, and only pandas exports it

from ebaml.core.ebm_classes import (
    ExplainableBoostingClassifier,
    ExplainableBoostingRegressor,
)
from ebaml.core.exceptions import InvalidOptionError

ExplainableBoostingModel = ExplainableBoostingClassifier | ExplainableBoostingRegressor

# The type of pd.NA. This is the only place in ebaml that imports pandas, so the rest of the code stays neutral.
PANDAS_NA_TYPE: type[NAType] = NAType

# A file system path, as the functions of ebaml accept it (types.md: inputs abstract).
type PathLike = str | os.PathLike[str]
# The bounds of one bin of a continuous feature.
type BinRange = tuple[float, float]
# The x values of a graph: the bins of a continuous feature, or the categories of a nominal one.
type XValues = Sequence[BinRange] | Sequence[str]
# The precision of an axis in digits, or "auto" to detect it from the range.
# nosemgrep: ebaml-no-literal-string-type -- the hint mixes a number with one text, so a StrEnum cannot hold it
type AxisPrecision = int | Literal["auto"] | None
# A data frame of any library that narwhals supports.
type Frame = nw.DataFrame[Any]
# A label of a class, as NumPy's tolist() and item() return it. The numeric tower lets float cover int and bool.
type ClassLabel = str | float
# A value of one feature of an instance. A row of a pandas DataFrame gives NumPy scalars, a nullable column gives pd.NA,
# and None, NaN and pd.NA are missing values.
type FeatureValue = str | float | Decimal | np.generic | NAType | None
# A JSON value of the texts for the prompts. The abstract containers keep a list[str] or a dict[str, float] assignable,
# so the hint also accepts a Sequence or a Mapping that msgspec cannot write (a range, a MappingProxyType). to_json of
# ebaml.core.json_codec raises for those when it writes the text. The numeric tower already lets float cover bool, but
# JSON has true and false as a type of its own, so the hint names bool.
type JSONValue = str | bool | float | Sequence[JSONValue] | Mapping[str, JSONValue] | None
# A JSON object: the fragment of a JSON document that a function builds and its caller merges or writes.
# A read-only JSON object, for a parameter that only reads the pairs (types.md: inputs abstract, outputs concrete).
type JSONMapping = Mapping[str, JSONValue]
type JSONObject = dict[str, JSONValue]


class Normalization(enum.StrEnum):
    """Normalization options for EBM graphs."""

    NONE = "none"
    MIN_MAX = "min_max"
    Z_SCORE = "z_score"


class FeatureType(enum.StrEnum):
    """Feature types for EBM graphs."""

    CONTINUOUS = "continuous"
    CATEGORICAL = "categorical"
    ORDINAL = "ordinal"
    NOMINAL = "nominal"
    BOOLEAN = "boolean"


class GraphMode(enum.StrEnum):
    """How a graph reaches the LLM: as text, as an image, or as both.

    ``TEXT`` works with every model. ``VISION`` and ``MIXED`` need a model that reads images.
    """

    TEXT = "text"
    VISION = "vision"
    MIXED = "mixed"


class RenderTiming(enum.StrEnum):
    """When ``describe_ebm`` renders the text of each graph.

    ``BEFORE_REQUESTS`` renders every graph before the first request, so a graph that cannot fit the token budget fails
    before the LLM is paid. ``WITH_REQUESTS`` renders each graph in the task that sends its request, so the rendering
    of one graph runs while the requests of the others wait for the LLM. A graph that fails then stops the call after
    the requests of the graphs before it.
    """

    BEFORE_REQUESTS = "before_requests"
    WITH_REQUESTS = "with_requests"


class VisionFallback(enum.StrEnum):
    """What a call in vision or mixed mode does when the model reads no images.

    ``RAISE`` raises ``VisionUnsupportedError``. ``TEXT`` sends the graph as text and emits a ``VisionFallbackWarning``.
    """

    TEXT = "text"
    RAISE = "raise"


class MonotoneDirection(enum.StrEnum):
    """The direction of a monotone graph."""

    INCREASING = "increasing"
    DECREASING = "decreasing"


class Direction(enum.StrEnum):
    """The direction that an edit gives a graph. ``AUTO`` lets the edit pick the better ``MonotoneDirection``."""

    INCREASING = MonotoneDirection.INCREASING.value
    DECREASING = MonotoneDirection.DECREASING.value
    AUTO = "auto"


class BudgetLevel(enum.StrEnum):
    """How an estimated number of tokens compares with the budget."""

    OK = "ok"
    WARN = "warn"
    OVER = "over"


class Transport(enum.StrEnum):
    """How an MCP server talks to its client."""

    STDIO = "stdio"
    STREAMABLE_HTTP = "streamable-http"


def normalize_feature_type(feature_type: str) -> FeatureType:
    """Normalize a feature type to the FeatureType enum.

    Parameters
    ----------
    feature_type : str
        The feature type to normalize.

    Returns
    -------
    FeatureType
        The normalized feature type.

    Raises
    ------
    InvalidOptionError.from_enum
        If an invalid feature type is provided.

    """
    if feature_type.upper() in FeatureType._member_names_:
        return FeatureType[feature_type.upper()]
    raise InvalidOptionError.from_enum(feature_type, FeatureType)


def coerce_enum[E: enum.Enum](enum_class: type[E], value: E | str) -> E:
    """Convert a value (a member or its string value) to a member of an enum.

    Parameters
    ----------
    enum_class : type[E]
        The enum class.
    value : E | str
        The member or the value to convert.

    Returns
    -------
    E
        The enum member.

    Raises
    ------
    InvalidOptionError.from_enum
        If the value is not a member of the enum.

    """
    try:
        return enum_class(value)
    except ValueError:
        raise InvalidOptionError.from_enum(str(value), enum_class) from None


def normalize_feature_types(
    feature_types: Iterable[str],
    reject_set: AbstractSet[FeatureType] | None = None,
) -> list[FeatureType]:
    """Normalize a list of feature types to the FeatureType enum.

    Parameters
    ----------
    feature_types: Iterable[str]
        The feature types.
    reject_set: AbstractSet[FeatureType], optional
        Set of feature types to reject.
        If a feature type is in this set, the function raises an InvalidOptionError.

    Returns
    -------
        list[FeatureType]: List of normalized feature types.

    Raises
    ------
    InvalidOptionError
        If an invalid feature type is provided or if a feature type is in the reject set.

    """
    normalized_feature_types = []
    reject_set = reject_set if reject_set is not None else set()
    accept_set = {f for f in FeatureType if f not in reject_set}
    for feature_type in feature_types:
        if feature_type.upper() in FeatureType._member_names_:
            value = FeatureType[feature_type.upper()]
            if value in reject_set:
                raise InvalidOptionError(feature_type, accept_set)
            normalized_feature_types.append(value)
        else:
            raise InvalidOptionError(feature_type, accept_set)
    return normalized_feature_types
