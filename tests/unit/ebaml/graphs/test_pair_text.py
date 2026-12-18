"""Tests for the reader of the text of a pair term."""

import pytest

from ebaml.core.custom_types import FeatureType
from ebaml.core.exceptions import GraphTextError, InvalidOptionError
from ebaml.graphs.pair_text import ParsedAxis, parse_pair_text

LINES = {
    "Term Name": "a & c",
    "Row Feature Name": "a",
    "Row Feature Type": "continuous",
    "Column Feature Name": "c",
    "Column Feature Type": "categorical",
    "Columns": '["x", "y"]',
    "Means": '{"(0, 1)": [0.5, -0.5]}',
    "Lower Bounds (95%-Confidence Interval)": '{"(0, 1)": [0.5, -0.5]}',
    "Upper Bounds (95%-Confidence Interval)": '{"(0, 1)": [0.5, -0.5]}',
}


def pair_text(**changes: str) -> str:
    lines = {**LINES, **{label.replace("_", " "): value for label, value in changes.items()}}
    return "".join(f"{label}: {value}\n" for label, value in lines.items())


def test_the_parser_reads_each_field_of_the_text() -> None:
    parsed = parse_pair_text(pair_text())
    assert parsed.term_name == "a & c"
    assert parsed.row == ParsedAxis("a", FeatureType.CONTINUOUS, [(0.0, 1.0)])
    # the text calls a nominal feature categorical, and the parser gives the type of the model back
    assert parsed.column == ParsedAxis("c", FeatureType.NOMINAL, ["x", "y"])
    assert (parsed.scores, parsed.stds, parsed.classes) == ([[0.5, -0.5]], [[0.0, 0.0]], [])


def test_the_parser_reads_categories_on_the_rows() -> None:
    text = pair_text(Row_Feature_Type="categorical").replace('"(0, 1)"', '"red"')
    assert parse_pair_text(text).row.x_vals == ["red"]


@pytest.mark.parametrize("columns", ['"x"', "[1, 2]", "not json"])
def test_the_parser_rejects_columns_that_are_not_a_list_of_strings(columns: str) -> None:
    with pytest.raises(GraphTextError, match="'Columns' line of the graph text is not a JSON list of strings"):
        parse_pair_text(pair_text(Columns=columns))


def test_the_parser_rejects_rows_with_another_count_of_columns() -> None:
    with pytest.raises(GraphTextError, match="has 3 columns, but its rows have 2 values"):
        parse_pair_text(pair_text(Columns='["x", "y", "z"]'))


@pytest.mark.parametrize("feature_type", ["boolean", "nominal"])
def test_the_parser_rejects_a_type_that_the_text_does_not_write(feature_type: str) -> None:
    with pytest.raises(InvalidOptionError, match=feature_type):
        parse_pair_text(pair_text(Column_Feature_Type=feature_type))


@pytest.mark.parametrize("label", ["Term Name", "Columns", "Row Feature Name", "Column Feature Type"])
def test_the_parser_names_a_missing_line(label: str) -> None:
    text = "".join(line + "\n" for line in pair_text().splitlines() if not line.startswith(f"{label}:"))
    with pytest.raises(GraphTextError, match=f"no '{label}' line"):
        parse_pair_text(text)
