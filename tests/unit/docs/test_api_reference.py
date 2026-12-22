"""Guard: the page ``docs/api.md`` lists each name that ``ebaml`` exports, and no other name."""

import re
from collections import Counter
from pathlib import Path

import ebaml

API_PAGE: Path = Path(__file__).resolve().parents[3] / "docs" / "api.md"
# mkdocstrings writes the docstring of the object that follows the three colons
ENTRY: re.Pattern[str] = re.compile(r"^::: (\S+)$", re.MULTILINE)


def test_the_api_reference_lists_each_exported_name_once_and_no_internal_name() -> None:
    entries = Counter(ENTRY.findall(API_PAGE.read_text(encoding="utf-8")))
    assert entries == Counter(f"ebaml.{name}" for name in ebaml.__all__)
