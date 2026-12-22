"""The lists of the docs pages keep the order of the nav of the site.

The nav of ``zensical.toml`` is the reading order of the documentation. ``llms.txt``, the table of the notebooks page
and the table of the README list the same pages. Each list is edited by hand, so a new page lands at any place unless a
test compares the order.
"""

import re
import tomllib
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

ROOT: Path = Path(__file__).resolve().parents[2]
CONFIGURATION = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))["project"]
SITE_URL: str = CONFIGURATION["site_url"]
# the address of a page of the site in a Markdown link, and the file of a notebook page in the notebooks table
SITE_LINK: re.Pattern[str] = re.compile(r"\]\(" + re.escape(SITE_URL) + r"([\w-]*)/?\)")
NOTEBOOK_ROW: re.Pattern[str] = re.compile(r"^\| \[[^\]]+\]\(([\w-]+-notebook)\.md\)", re.MULTILINE)
LLMS_SECTION: re.Pattern[str] = re.compile(r"^## ", re.MULTILINE)
type NavEntry = dict[str, str | list[NavEntry]]


def nav_slugs(entries: Sequence[NavEntry]) -> Iterator[str]:
    """Walk the nav and give the slug of each page, in the order of the sidebar.

    Parameters
    ----------
    entries
        The nav, or one section of it: each entry maps a title to a file or to a section.

    Yields
    ------
    str
        The address of the page below the site, which is empty for the home page.

    """
    for entry in entries:
        for target in entry.values():
            if isinstance(target, str):
                yield "" if target == "index.md" else target.removesuffix(".md")
            else:
                yield from nav_slugs(target)


NAV: tuple[str, ...] = tuple(nav_slugs(CONFIGURATION["nav"]))


def in_nav_order(slugs: Sequence[str]) -> list[str]:
    return sorted(slugs, key=NAV.index)


@pytest.mark.parametrize("path", ["docs/llms.txt", "README.md"])
def test_the_links_to_the_site_follow_the_nav(path: str) -> None:
    text = (ROOT / path).read_text(encoding="utf-8")
    # each table or section is a list of its own
    blocks = LLMS_SECTION.split(text) if path == "docs/llms.txt" else [text.partition("## Learn more")[2]]
    for block in blocks:
        rows = "\n".join(line for line in block.splitlines() if line.startswith(("- [", "| [")))
        slugs = SITE_LINK.findall(rows)
        assert slugs == in_nav_order(slugs)


def test_the_notebooks_table_follows_the_nav() -> None:
    slugs = NOTEBOOK_ROW.findall((ROOT / "docs" / "notebooks.md").read_text(encoding="utf-8"))
    assert slugs == [slug for slug in NAV if slug.endswith("-notebook")]
