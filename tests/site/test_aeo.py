"""Score how well an answer engine can read, quote and cite the site, and hold the score to a budget of 100.

An answer engine (ChatGPT search, Claude, Perplexity, Google AI Overviews) answers a question with text from a page,
and names the page as its source. Lighthouse scores the signals of a search engine (SEO). This module scores the
signals that an answer engine reads in addition (AEO):

| Audit | The answer engine reads |
| --- | --- |
| ``llms-txt`` | ``llms.txt`` (<https://llmstxt.org>): a Markdown map of the site, with a link to each page. |
| ``structured-data`` | A JSON-LD block of schema.org with the title, the description and the address of the page. |
| ``software-entity`` | On the home page, a ``SoftwareSourceCode`` node with the repository and the license. |
| ``open-graph`` | The Open Graph tags: the title, the description and the address of a quoted page. |
| ``answer-description`` | A description of 50 to 160 characters, which it shows in full next to a source. |
| ``descriptive-title`` | A title that names the content of the page. "Home" names no content. |

Each audit gives one line for each page and fault. The score is the share of audits with no fault. The pages come
from the nav of ``zensical.toml``, so a new page gets every audit. The suite reads the built files, because an answer
engine reads the HTML that the server sends and runs no script.

The site has no ``robots.txt``: a crawler reads it only at the root of the host, and the project site of GitHub Pages
lives under ``/EBaMl/``.
"""

import html.parser
import itertools
import re
from collections.abc import Callable, Mapping, Sequence
from typing import override

import attrs
import msgspec

from tests.site.conftest import CONFIGURATION, NAV_PAGES, Site

SCHEMA_CONTEXT = "https://schema.org"
OPEN_GRAPH_PROPERTIES = ("og:title", "og:description", "og:url", "og:type", "og:site_name")
DESCRIPTION_LENGTHS = range(50, 161)
SITE_NAME_SEPARATOR = " - "
GENERIC_TITLES = frozenset({"Home", "Index", "Untitled"})
# A link of llms.txt: [name](address), with an optional ": notes" after it.
LLMS_LINK: re.Pattern[str] = re.compile(r"^- \[([^\]]+)\]\(([^)]+)\)", re.MULTILINE)
FULL_SCORE = 1.0


class _HeadParser(html.parser.HTMLParser):
    """Collect the title, the meta tags, the canonical link and the JSON-LD blocks of a page."""

    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self.meta: dict[str, str] = {}
        self.canonical = ""
        self.json_ld: list[str] = []
        self._in_title = False
        self._in_json_ld = False

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name: value or "" for name, value in attrs}
        if tag == "title":
            self._in_title = True
        elif tag == "meta" and "content" in values:
            self.meta[values.get("name") or values.get("property", "")] = values["content"]
        elif tag == "link" and values.get("rel") == "canonical":
            self.canonical = values.get("href", "")
        elif tag == "script" and values.get("type") == "application/ld+json":
            self._in_json_ld = True
            self.json_ld.append("")

    @override
    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag == "script":
            self._in_json_ld = False

    @override
    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._in_json_ld:
            self.json_ld[-1] += data


@attrs.frozen
class PageHead:
    """The facts of the head of one page that an answer engine reads.

    Attributes
    ----------
    path: str
        The path of the page, relative to the root of the site.
    title: str
        The title, without the name of the site.
    meta: Mapping[str, str]
        The content of each meta tag, by its ``name`` or its ``property``.
    canonical: str
        The canonical address, or the empty string.
    json_ld: Sequence[str]
        The text of each JSON-LD block.

    """

    path: str
    title: str
    meta: Mapping[str, str]
    canonical: str
    json_ld: Sequence[str]

    def schema_nodes(self) -> list[dict[str, object]]:
        """Give the nodes of the JSON-LD blocks, with the nodes of each ``@graph`` flat.

        Returns
        -------
        list[dict[str, object]]
            The nodes. A block that is not JSON gives none.

        """
        nodes: list[dict[str, object]] = []
        for block in self.json_ld:
            try:
                document = msgspec.json.decode(block)
            except msgspec.DecodeError:
                continue
            if document.get("@context") == SCHEMA_CONTEXT:
                nodes.extend(document.get("@graph", [document]))
        return nodes


def _read_head(site: Site, path: str) -> PageHead:
    parser = _HeadParser()
    parser.feed((site.directory / path / "index.html").read_text(encoding="utf-8"))
    title = parser.title.strip().removesuffix(SITE_NAME_SEPARATOR + CONFIGURATION["site_name"])
    return PageHead(path=path, title=title, meta=parser.meta, canonical=parser.canonical, json_ld=parser.json_ld)


def _llms_txt(site: Site, heads: Sequence[PageHead]) -> list[str]:
    """Check that ``llms.txt`` follows the format of llmstxt.org and links each page of the nav.

    Returns
    -------
    list[str]
        One line for each fault.

    """
    path = site.directory / "llms.txt"
    if not path.is_file():
        return ["llms.txt: the site has no llms.txt"]
    text = path.read_text(encoding="utf-8")
    faults = []
    if not text.startswith(f"# {CONFIGURATION['site_name']}\n"):
        faults.append("llms.txt: the first line is not the H1 of the site name")
    if not re.search(r"^> \S", text, re.MULTILINE):
        faults.append("llms.txt: no blockquote summary")
    linked = {address.removeprefix(CONFIGURATION["site_url"]) for _, address in LLMS_LINK.findall(text)}
    faults.extend(f"llms.txt: no link to {address}" for head in heads if (address := head.path) not in linked)
    faults.extend(
        f"llms.txt: the link {address} names no page" for address in sorted(linked) if address not in NAV_PAGES
    )
    return faults


def _structured_data(_: Site, heads: Sequence[PageHead]) -> list[str]:
    """Check that each page has a schema.org node with its title, its description and its canonical address.

    Returns
    -------
    list[str]
        One line for each fault.

    """
    faults = []
    for head in heads:
        nodes = [node for node in head.schema_nodes() if node.get("url") == head.canonical]
        if not any(
            node.get("headline", node.get("name")) == head.title
            and node.get("description") == head.meta.get("description")
            for node in nodes
        ):
            faults.append(f"/{head.path}: no schema.org node with the title, description and address of the page")
    return faults


def _software_entity(_: Site, heads: Sequence[PageHead]) -> list[str]:
    """Check that the home page names the package as a ``SoftwareSourceCode`` with its repository and license.

    Returns
    -------
    list[str]
        One line for each fault.

    """
    (home,) = (head for head in heads if not head.path)
    for node in home.schema_nodes():
        if (
            node.get("@type") == "SoftwareSourceCode"
            and node.get("name") == CONFIGURATION["site_name"]
            and node.get("codeRepository") == CONFIGURATION["repo_url"]
            and node.get("license")
        ):
            return []
    return ["/: no SoftwareSourceCode node with the name, the repository and the license of the package"]


def _open_graph(_: Site, heads: Sequence[PageHead]) -> list[str]:
    """Check the Open Graph tags of each page.

    Returns
    -------
    list[str]
        One line for each fault.

    """
    faults = [
        f"/{head.path}: no {name}"
        for head, name in itertools.product(heads, OPEN_GRAPH_PROPERTIES)
        if not head.meta.get(name)
    ]
    faults.extend(
        f"/{head.path}: og:url is not the canonical address"
        for head in heads
        if head.meta.get("og:url") != head.canonical
    )
    return faults


def _answer_description(_: Site, heads: Sequence[PageHead]) -> list[str]:
    """Check that the description of each page has a length that an answer engine shows in full.

    Returns
    -------
    list[str]
        One line for each fault.

    """
    return [
        f"/{head.path}: the description has {length} characters"
        for head in heads
        if (length := len(head.meta.get("description", ""))) not in DESCRIPTION_LENGTHS
    ]


def _descriptive_title(_: Site, heads: Sequence[PageHead]) -> list[str]:
    """Check that no title is a generic word.

    Returns
    -------
    list[str]
        One line for each fault.

    """
    return [
        f"/{head.path}: the title {head.title!r} names no content" for head in heads if head.title in GENERIC_TITLES
    ]


AUDITS: Mapping[str, Callable[[Site, Sequence[PageHead]], list[str]]] = {
    "llms-txt": _llms_txt,
    "structured-data": _structured_data,
    "software-entity": _software_entity,
    "open-graph": _open_graph,
    "answer-description": _answer_description,
    "descriptive-title": _descriptive_title,
}


def test_the_aeo_score_of_the_site_is_full(site: Site) -> None:
    heads = [_read_head(site, path) for path in NAV_PAGES]
    faults = {name: audit(site, heads) for name, audit in AUDITS.items()}
    score = sum(not found for found in faults.values()) / len(AUDITS)
    lines = [f"{name}: {line}" for name, found in faults.items() for line in found]
    assert score == FULL_SCORE, "\n".join([f"AEO score {score:.2f} of {FULL_SCORE:.2f}", *lines])
