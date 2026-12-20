"""Read the textual representation of a pair term back: the inverse of ``PairGraph.to_text``."""

import re

import attrs

from ebaml.core.custom_types import FeatureType, Interval, normalize_feature_type
from ebaml.core.exceptions import GraphTextError, InvalidOptionError
from ebaml.core.json_codec import JSONDecodeError, from_json_as
from ebaml.graphs.graph_text import parse_str_tuple_to_float_tuple, read_series, search_line

_TERM_LINE = re.compile(r"^[ \t]*Term Name: (.*)$", re.MULTILINE)
_COLUMNS_LINE = re.compile(r"^[ \t]*Columns: (.*)$", re.MULTILINE)
# the text names a nominal feature categorical, as the text of a feature does
_TEXT_TYPES = {FeatureType.CONTINUOUS: FeatureType.CONTINUOUS, FeatureType.CATEGORICAL: FeatureType.NOMINAL}


@attrs.frozen
class ParsedAxis:
    """The fields of one axis of a pair term that ``parse_pair_text`` reads. They are the fields of ``PairAxis``."""

    feature_name: str
    feature_type: FeatureType
    x_vals: list[Interval] | list[str]


@attrs.frozen
class ParsedPair:
    """The fields of a pair term that ``parse_pair_text`` reads. They are the fields of ``PairGraph``."""

    term_name: str
    row: ParsedAxis
    column: ParsedAxis
    # one row per row bin, one column per column bin, and one score per class for a multiclass text
    scores: list[list[float]] | list[list[list[float]]]
    stds: list[list[float]] | list[list[list[float]]]
    classes: list[str]


def _axis(text: str, label: str, keys: list[str]) -> ParsedAxis:
    """Read the name and the type of one axis, and its bins from their keys.

    Parameters
    ----------
    text: str
        The text of the pair term.
    label: str
        ``Row`` or ``Column``.
    keys: list[str]
        The key of each bin of the axis, as the text writes it.

    Returns
    -------
    ParsedAxis
        The name, the type and the bins of the axis.

    Raises
    ------
    InvalidOptionError
        If the type is not continuous or categorical.

    """
    name_line = re.compile(rf"^[ \t]*{label} Feature Name: (.*)$", re.MULTILINE)
    type_line = re.compile(rf"^[ \t]*{label} Feature Type: (.*)$", re.MULTILINE)
    feature_name = search_line(name_line, text, f"{label} Feature Name").group(1).strip()
    text_type = normalize_feature_type(search_line(type_line, text, f"{label} Feature Type").group(1).strip())
    if text_type not in _TEXT_TYPES:
        raise InvalidOptionError(text_type, list(_TEXT_TYPES))
    feature_type = _TEXT_TYPES[text_type]
    if feature_type is FeatureType.CONTINUOUS:
        return ParsedAxis(feature_name, feature_type, [parse_str_tuple_to_float_tuple(key) for key in keys])
    return ParsedAxis(feature_name, feature_type, keys)


def parse_pair_text(text: str) -> ParsedPair:
    """Read the fields of a pair term from its textual representation. The inverse of ``PairGraph.to_text``.

    The text may contain other lines, such as the preamble. ``read_series`` reads the means and the bounds, and
    estimates the standard deviations from the bounds, so they are only as precise as the rounding of the text.

    Parameters
    ----------
    text: str
        The text of the pair term, with the confidence bounds included.

    Returns
    -------
    ParsedPair
        The name of the term, its two axes, the scores, the standard deviations and the classes. ``search_line`` and
        ``read_series`` raise ``GraphTextError`` for a line that is missing or wrong.

    Raises
    ------
    GraphTextError
        If the ``Columns`` line is not a JSON list of strings, or its length differs from the rows of the means.

    """
    term_name = search_line(_TERM_LINE, text, "Term Name").group(1).strip()
    columns_line = search_line(_COLUMNS_LINE, text, "Columns").group(1)
    try:
        column_keys: list[str] = from_json_as(columns_line, list[str])
    except JSONDecodeError as error:
        msg = "The 'Columns' line of the graph text is not a JSON list of strings."
        raise GraphTextError(msg) from error
    series = read_series(text, list[float])
    if series.scores.shape[1] != len(column_keys):
        msg = f"The graph text has {len(column_keys)} columns, but its rows have {series.scores.shape[1]} values."
        raise GraphTextError(msg)
    return ParsedPair(
        term_name=term_name,
        row=_axis(text, "Row", series.keys),
        column=_axis(text, "Column", column_keys),
        scores=series.scores.tolist(),
        stds=series.stds.tolist(),
        classes=series.classes,
    )
