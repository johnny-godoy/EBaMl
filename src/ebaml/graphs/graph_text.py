"""Helpers for the textual representation of EBM graphs: the JSON lines, and how to read a graph text back."""

import math
import re
from collections.abc import Iterable, Sequence
from types import GenericAlias
from typing import Self

import attrs
import numpy as np
import numpy.typing as npt
import scipy

from ebaml.core.custom_types import BinRange, FeatureType, XValues, normalize_feature_type
from ebaml.core.exceptions import GraphTextError, InvalidOptionError, OptionRangeError
from ebaml.core.json_codec import JSONDecodeError, from_json_as, to_json

# the lines of the textual representation of a graph, as written by ``EBMGraph.to_text``
_NAME_LINE = re.compile(r"^[ \t]*Feature Name: (.*)$", re.MULTILINE)
_TYPE_LINE = re.compile(r"^[ \t]*Feature Type: (.*)$", re.MULTILINE)
_MEANS_LINE = re.compile(r"^[ \t]*Means: (.*)$", re.MULTILINE)
_LOWER_LINE = re.compile(r"^[ \t]*Lower Bounds \((\d+(?:\.\d+)?)%-Confidence Interval\): (.*)$", re.MULTILINE)
_UPPER_LINE = re.compile(r"^[ \t]*Upper Bounds \((\d+(?:\.\d+)?)%-Confidence Interval\): (.*)$", re.MULTILINE)
_CLASS_LINE = re.compile(r"^[ \t]*Class: (.*)$", re.MULTILINE)


# A key with none of these characters is its own JSON string between two quotes: JSON escapes only the quote, the
# backslash and the control characters below U+0020, and msgspec writes every other character as it is.
_PLAIN_KEY = re.compile(r'[^"\\\x00-\x1f]*')


def _json_string(key: str) -> str:
    """Write one key as a JSON string.

    Parameters
    ----------
    key: str
        The key.

    Returns
    -------
    str
        The key between two quotes, escaped as ``to_json`` escapes it.

    """
    return f'"{key}"' if _PLAIN_KEY.fullmatch(key) else to_json(key).decode()


@attrs.frozen
class JSONKeys:
    r"""The keys of the JSON lines of one graph, each written once.

    A graph text has three lines for each class (the means and the two bounds), and every line has the same keys. So
    the graph text writes the keys once, and joins them with the values of each line.

    Attributes
    ----------
    texts: Sequence[str]
        Each key, written as a JSON string.

    Examples
    --------
    >>> keys = JSONKeys.of([("0.0", "1.5"), "red"])
    >>> keys.object(["0.25", "-1.0"])
    '{"(0.0, 1.5)": 0.25, "red": -1.0}'
    >>> print(JSONKeys.of(['Master "B"']).object(["0.5"]))
    {"Master \"B\"": 0.5}

    """

    texts: Sequence[str]

    @classmethod
    def of(cls, x_vals: Sequence[str | tuple[float | str, float | str]]) -> Self:
        """Write the x values of a graph as JSON keys.

        Parameters
        ----------
        x_vals : Sequence[str | tuple[float | str, float | str]]
            The x values. The graph text passes interval ends as rounded strings.

        Returns
        -------
        JSONKeys
            The keys. An interval becomes ``"(low, high)"``, and each key is escaped as a JSON string.

        """
        return cls([_json_string(f"({x[0]}, {x[1]})" if isinstance(x, tuple) else x) for x in x_vals])

    def object(self, y_vals: Iterable[float | str]) -> str:
        """Join the keys with one value for each key into a JSON object.

        Parameters
        ----------
        y_vals : Iterable[float | str]
            The y values. The graph text passes them as rounded strings.

        Returns
        -------
        str
            The JSON object. The y values are written as they are, to keep their exact digits.

        """
        return "{" + ", ".join(f"{key}: {y}" for key, y in zip(self.texts, y_vals, strict=True)) + "}"


def rounded_x_vals(
    x_vals: XValues,
    x_axis_precision: int | None,
    # nosemgrep: ebaml-return-attrs-not-container -- a list of bins, not of fields
) -> list[str | tuple[float | str, float | str]]:
    """Round the ends of the intervals of a graph axis, for the text.

    Rounding can hide a cut that matters, so it is an option of the caller. It removes the trailing digits that some
    EBMs write in their cuts (for example an age with 10 significant digits). A category has no ends, so it stays as
    it is.

    Parameters
    ----------
    x_vals: XValues
        The bins of the axis: intervals or categories.
    x_axis_precision: int, optional
        The number of decimals of the ends. If None, the bins stay as they are.

    Returns
    -------
    list[str | tuple[float | str, float | str]]
        The bins, with each end of an interval written as a rounded string.

    Examples
    --------
    >>> rounded_x_vals([(0.123, 1.987), "red"], 1)
    [('0.1', '2.0'), 'red']

    """
    if x_axis_precision is None:
        return list(x_vals)
    return [
        (str(np.round(float(x[0]), x_axis_precision)), str(np.round(float(x[1]), x_axis_precision)))
        if isinstance(x, tuple)
        else x
        for x in x_vals
    ]


# The factor of each confidence level that a call asked for. scipy takes about 0.1 ms for one factor, and to_text asks
# again for each class at each of up to 101 simplification levels of a graph. A process uses few levels, so the cache
# stays small.
_FACTORS: dict[float, float] = {}


def confidence_factor(confidence_level: float) -> float:
    """Find the number of standard deviations between a score and the bounds of its confidence interval.

    The bounds use the normal approximation. The graph text and the graph image both call this function, so their
    bounds agree.

    Parameters
    ----------
    confidence_level: float
        The confidence level of the bounds, for example 0.95.

    Returns
    -------
    float
        The factor: the bounds are the score plus and minus the factor times the standard deviation.

    Raises
    ------
    OptionRangeError
        If the confidence level is not between 0 and 1, both excluded. At 1 the bounds are infinite, which is not
        valid JSON, and at 0 they equal the score, so the text cannot give the standard deviation back.

    Examples
    --------
    >>> round(confidence_factor(0.95), 3)
    1.96

    """
    if not 0 < confidence_level < 1:
        msg = f"confidence_level must be between 0 and 1, both excluded. Got {confidence_level}."
        raise OptionRangeError(msg)
    factor = _FACTORS.get(confidence_level)
    if factor is None:
        factor = float(scipy.stats.norm.interval(confidence_level, loc=0, scale=1)[1])
        _FACTORS[confidence_level] = factor
    return factor


# nosemgrep: ebaml-return-attrs-not-container -- an interval is a homogeneous pair, like EBMGraph.x_vals
def parse_str_tuple_to_float_tuple(str_tuple: str) -> BinRange:
    """Parse a string tuple to a float tuple.

    Parameters
    ----------
    str_tuple : str
        The string tuple to parse.

    Returns
    -------
    BinRange
        The parsed float tuple.

    Raises
    ------
    GraphTextError
        If the text is not two numbers in brackets.

    Examples
    --------
    >>> parse_str_tuple_to_float_tuple("(0.5, 2)")
    (0.5, 2.0)
    >>> parse_str_tuple_to_float_tuple("(a, b)")
    Traceback (most recent call last):
    ...
    ebaml.core.exceptions.GraphTextError: '(a, b)' is not an interval of two numbers.

    """
    try:
        low, high = (float(part) for part in str_tuple[1:-1].split(","))
    except ValueError as error:
        msg = f"{str_tuple!r} is not an interval of two numbers."
        raise GraphTextError(msg) from error
    return low, high


def search_line(pattern: re.Pattern[str], text: str, what: str) -> re.Match[str]:
    """Find a line of the textual representation of a graph.

    Parameters
    ----------
    pattern: re.Pattern[str]
        The pattern of the line.
    text: str
        The text that contains the graph.
    what: str
        The name of the line, for the error message.

    Returns
    -------
    re.Match[str]
        The match of the first line that fits the pattern.

    Raises
    ------
    GraphTextError
        If the text has no such line.

    """
    match = pattern.search(text)
    if match is None:
        msg = f"The graph text has no '{what}' line."
        raise GraphTextError(msg)
    return match


def _load_line(
    line: str,
    what: str,
    value_type: type[float] | GenericAlias,
    # nosemgrep: ebaml-return-attrs-not-container -- the keys are bins, which change by graph
) -> dict[str, float] | dict[str, list[float]]:
    """Read the JSON object of one line of the textual representation of a graph.

    Parameters
    ----------
    line: str
        The JSON text of the line.
    what: str
        The name of the line, for the error message.
    value_type: type[float] | GenericAlias
        The type of the value of each key, as ``read_series`` takes it.

    Returns
    -------
    dict[str, float] | dict[str, list[float]]
        The value of each bin.

    Raises
    ------
    GraphTextError
        If the line is not valid JSON, or not a JSON object of values of the type.

    """
    try:
        values = from_json_as(line, GenericAlias(dict, (str, value_type)))
    except JSONDecodeError as error:
        msg = f"The '{what}' line of the graph text is not valid JSON."
        raise GraphTextError(msg) from error
    return values


@attrs.frozen
class _Series:
    """The keys, the means and the standard deviations of one series of a graph text."""

    keys: list[str]
    scores: npt.NDArray[np.float64]
    stds: npt.NDArray[np.float64]


def _parse_series(text: str, value_type: type[float] | GenericAlias) -> _Series:
    """Read the means and the confidence bounds of one series of a graph text.

    Parameters
    ----------
    text: str
        The text of the series: the means line and both bounds lines.
    value_type: type[float] | GenericAlias
        The type of the value of each key.

    Returns
    -------
    _Series
        The keys, the means and the standard deviations estimated from the bounds.

    Raises
    ------
    GraphTextError
        If a line is missing, is not valid JSON, the means and the bounds do not share the same keys or the same
        shape, or the bounds do not share one confidence level between 0% and 100%, both excluded.

    """
    means = _load_line(search_line(_MEANS_LINE, text, "Means").group(1), "Means", value_type)
    lower_match = search_line(_LOWER_LINE, text, "Lower Bounds")
    lower = _load_line(lower_match.group(2), "Lower Bounds", value_type)
    upper_match = search_line(_UPPER_LINE, text, "Upper Bounds")
    upper = _load_line(upper_match.group(2), "Upper Bounds", value_type)
    if not means.keys() == lower.keys() == upper.keys():
        msg = "The means and the confidence bounds of the graph text do not have the same keys."
        raise GraphTextError(msg)
    if not math.isclose(float(lower_match.group(1)), float(upper_match.group(1))):
        msg = "The lower and the upper bounds of the graph text do not have the same confidence level."
        raise GraphTextError(msg)
    try:
        factor = confidence_factor(float(lower_match.group(1)) / 100)
    except OptionRangeError as error:
        msg = f"The confidence level of the graph text is {lower_match.group(1)}%, not between 0% and 100%."
        raise GraphTextError(msg) from error
    try:
        scores, lows, highs = (np.array(list(line.values()), dtype=float) for line in (means, lower, upper))
    except ValueError as error:
        # numpy refuses rows of different lengths
        msg = "The rows of a line of the graph text do not have the same length."
        raise GraphTextError(msg) from error
    if not scores.shape == lows.shape == highs.shape:
        msg = "The means and the confidence bounds of the graph text do not have the same shape."
        raise GraphTextError(msg)
    return _Series(keys=list(means), scores=scores, stds=(highs - lows) / 2 / factor)


@attrs.frozen
class TextSeries:
    """The series of a graph text: the keys, the scores and the standard deviations, with the classes.

    Attributes
    ----------
    keys: list[str]
        The key of each bin, as the JSON lines write it.
    scores: npt.NDArray[np.float64]
        The means: one entry for each key, with one more axis of one column per class for a multiclass text.
    stds: npt.NDArray[np.float64]
        The standard deviations, with the shape of the scores.
    classes: list[str]
        The class of each series, in the order of the text. Empty for a text with one series.

    """

    keys: list[str]
    scores: npt.NDArray[np.float64]
    stds: npt.NDArray[np.float64]
    classes: list[str]


def read_series(text: str, value_type: type[float] | GenericAlias) -> TextSeries:
    """Read the means and the bounds of each series of a graph text.

    A graph of a multiclass classifier has one series per class: a ``Class:`` line, then the means and the bounds of
    that class. The standard deviations are estimated from the bounds with the normal approximation, at the confidence
    level that the bounds are labeled with, so they are only as precise as the rounding of the text.

    Parameters
    ----------
    text: str
        The text of the graph, with the confidence bounds included.
    value_type: type[float] | GenericAlias
        The type of the value of each key: ``float`` for the graph of a feature, ``list[float]`` for a pair term.

    Returns
    -------
    TextSeries
        The keys, the scores, the standard deviations and the classes.

    Raises
    ------
    GraphTextError
        If a series has a line that is missing or not valid JSON, its means and bounds do not share the same keys,
        shape or confidence level, the classes do not share the same keys, or a multiclass text has a series before
        its first ``Class:`` line.

    """
    class_lines = list(_CLASS_LINE.finditer(text))
    if not class_lines:
        series = _parse_series(text, value_type)
        return TextSeries(keys=series.keys, scores=series.scores, stds=series.stds, classes=[])
    if _MEANS_LINE.search(text, 0, class_lines[0].start()):
        msg = "The graph text has a series before its first 'Class' line."
        raise GraphTextError(msg)
    # the series of a class runs from its Class line to the next one
    ends = [match.start() for match in class_lines[1:]] + [len(text)]
    by_class = [
        _parse_series(text[match.end() : end], value_type) for match, end in zip(class_lines, ends, strict=True)
    ]
    if any(series.keys != by_class[0].keys or series.scores.shape != by_class[0].scores.shape for series in by_class):
        msg = "The classes of the graph text do not have the same keys."
        raise GraphTextError(msg)
    return TextSeries(
        keys=by_class[0].keys,
        # the classes are the last axis, as in the scores of a multiclass graph
        scores=np.stack([series.scores for series in by_class], axis=-1),
        stds=np.stack([series.stds for series in by_class], axis=-1),
        # to_text writes each label as it is, so a space at either end belongs to the label
        classes=[match.group(1) for match in class_lines],
    )


@attrs.frozen
class ParsedGraph:
    """The fields of a graph that ``parse_graph_text`` reads from a text. They are the fields of ``EBMGraph``."""

    feature_name: str
    feature_type: FeatureType
    x_vals: list[BinRange]
    # one score per bin, or one row per bin with one score per class
    scores: list[float] | list[list[float]]
    stds: list[float] | list[list[float]]
    classes: list[str]


def parse_graph_text(text: str) -> ParsedGraph:
    """Read the fields of a graph from its textual representation. The inverse of ``EBMGraph.to_text``.

    The text may contain other lines (such as the preamble or an LLM prompt around the graph). Only the lines
    that ``EBMGraph.to_text`` writes are read: the name, the type, the means and both confidence bounds.
    ``read_series`` reads the series, and the scores and the standard deviations of a multiclass text have one row
    per bin and one column per class.

    Parameters
    ----------
    text: str
        The text of the graph, with the confidence bounds included.

    Returns
    -------
    ParsedGraph
        The feature name, the feature type, the x-axis intervals, the scores, the standard deviations and the classes.
        ``search_line`` and ``read_series`` raise ``GraphTextError`` for a line that is missing or wrong.

    Raises
    ------
    InvalidOptionError
        If the feature type is not continuous.

    """
    feature_name = search_line(_NAME_LINE, text, "Feature Name").group(1).strip()
    feature_type = normalize_feature_type(search_line(_TYPE_LINE, text, "Feature Type").group(1).strip())
    if feature_type is not FeatureType.CONTINUOUS:
        raise InvalidOptionError(feature_type, [FeatureType.CONTINUOUS])
    series = read_series(text, float)
    return ParsedGraph(
        feature_name=feature_name,
        feature_type=feature_type,
        x_vals=[parse_str_tuple_to_float_tuple(interval) for interval in series.keys],
        scores=series.scores.tolist(),
        stds=series.stds.tolist(),
        classes=series.classes,
    )
