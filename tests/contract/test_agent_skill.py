"""What the agent skill of the package promises to a coding agent and to the tools that install it.

``library-skills`` looks for ``.agents/skills/<name>/SKILL.md`` in an installed package, and an agent chooses a skill
from the ``name`` and the ``description`` of its front matter (https://agentskills.io/specification). The code blocks
of the skill run with the examples of the docs (``tests/docs/conftest.py``). This file checks the other parts.
"""

import re
from pathlib import Path

import pytest
import yaml

import ebaml

SKILL: Path = Path(ebaml.__file__).parent / ".agents" / "skills" / "ebaml"
PAGES: list[Path] = sorted(SKILL.rglob("*.md"))
# the limits of the specification, and its advice for the length of the file that an agent always reads in full
MAX_DESCRIPTION_LENGTH = 1024
MAX_SKILL_LINES = 500
CODE_SPAN: re.Pattern[str] = re.compile(r"`([^`\n]+)`")
CODE_BLOCK: re.Pattern[str] = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
# One repetition only, so that the search takes linear time. The function class_names drops the names with one capital.
CAPITALIZED_NAME: re.Pattern[str] = re.compile(r"(?<![\w.])[A-Z][A-Za-z]*\b")
# a class name in CamelCase, such as EditSession, has two capitals or more, and no word of plain text does
MIN_CAPITALS = 2
LINK: re.Pattern[str] = re.compile(r"\]\(([^)\s]+)\)")
# the classes of interpret and of Python that the skill names too
OTHER_CLASSES = {"ExplainableBoostingClassifier", "ExplainableBoostingRegressor", "ValueError"}


def class_names(text: str) -> set[str]:
    """Find the class names in the code spans of a Markdown text, without its code blocks.

    Parameters
    ----------
    text
        The Markdown text.

    Returns
    -------
    set[str]
        The names.

    """
    spans = CODE_SPAN.findall(CODE_BLOCK.sub("", text))
    names = {name for span in spans for name in CAPITALIZED_NAME.findall(span)}
    return {name for name in names if not name.isupper() and sum(map(str.isupper, name)) >= MIN_CAPITALS}


def test_the_guard_finds_the_class_names_of_code_spans_only() -> None:
    text = "Use `EditSession(ebm)` or `EBMGraph.from_ebm`, not PlainWords.\n```python\nInBlock()\n```\n`LLMReplyError`"
    assert class_names(text) == {"EditSession", "EBMGraph", "LLMReplyError"}


def test_the_front_matter_meets_the_specification() -> None:
    _, front_matter, _ = (SKILL / "SKILL.md").read_text(encoding="utf-8").split("---\n", 2)
    fields = yaml.safe_load(front_matter)
    assert fields["name"] == SKILL.name
    assert 0 < len(fields["description"]) <= MAX_DESCRIPTION_LENGTH


def test_the_skill_is_short_enough_to_read_in_full() -> None:
    assert len((SKILL / "SKILL.md").read_text(encoding="utf-8").splitlines()) <= MAX_SKILL_LINES


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_each_class_that_the_text_names_is_public(page: Path) -> None:
    unknown = class_names(page.read_text(encoding="utf-8")) - set(ebaml.__all__) - OTHER_CLASSES
    assert unknown == set()


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_each_relative_link_leads_to_a_file_of_the_skill(page: Path) -> None:
    targets = [target for target in LINK.findall(page.read_text(encoding="utf-8")) if "://" not in target]
    files = [target.partition("#")[0] for target in targets]
    assert [file for file in files if file and not (page.parent / file).is_file()] == []


def test_the_skill_file_links_to_every_reference() -> None:
    linked = set(LINK.findall((SKILL / "SKILL.md").read_text(encoding="utf-8")))
    assert {page.relative_to(SKILL).as_posix() for page in SKILL.glob("references/*.md")} <= linked
