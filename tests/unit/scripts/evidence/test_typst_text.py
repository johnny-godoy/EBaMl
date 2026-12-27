"""Tests for the search of typed numbers in a Typst file."""

import pytest
from scripts.evidence.typst_text import typed_numbers


def found(source: str) -> list[str]:
    return [number.text for number in typed_numbers(source)]


@pytest.mark.parametrize(
    ("source", "numbers"),
    [
        ("The first run has 45 right answers.", ["45"]),
        ("At most 10,000 rows, and 63.5 % of them.", ["10,000", "63.5"]),
        ("The share is #percent(data.right.mean, digits: 1) here.", []),
        ("In #data.answers.filter(answer => answer.right).len() of 52 cases.", ["52"]),
        ("#figure(caption: [A 95 % interval], table(columns: 2, [All], [45 of 52]))", ["95", "45", "52"]),
        ('#let limit = 5\n#set text(size: 9pt)\n#import "report.typ": *\nText 7', ["7"]),
        ("#if value < 5 [below 6] else { fixed(value, 4) } and 7", ["6", "7"]),
        ("#for row in rows { [row 3] }", ["3"]),
        ("== Part 2 of it\nText", []),
        ("Run `--min-support 0` and $R^2$, see @table-2 // 9\n<label-4>", []),
        ("```bash\nrun 12\n```", []),
        ("GPT-4 and T5 and utf8 are names", []),
        ("HELOC writes -8 for it", ["8"]),
        ('#text("a string with 12 and ]") then 3', ["3"]),
        ("[45 of 52] in a table", ["45", "52"]),
        ("A sentence. #name. Then 4", ["4"]),
    ],
)
def test_only_the_numbers_of_the_text_count(source: str, numbers: list[str]) -> None:
    assert found(source) == numbers


def test_a_number_has_its_line_and_its_position() -> None:
    (number,) = typed_numbers("one\ntwo 34\n")
    assert (number.line, number.position) == (2, 8)
