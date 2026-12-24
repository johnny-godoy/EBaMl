"""Drive the real web page of GAM Changer in a headless browser, as a person does with a mouse.

``write_page`` renders the page of the ``gamchanger`` package for a model. ``make_edit`` drags a selection over the
graph, clicks a tool, confirms the edit in the history, and saves the ``.gamchanger`` file.
"""

import contextlib
import html
import os
from collections.abc import Generator, Mapping
from pathlib import Path

import attrs
import msgspec
from gamchanger import gamchanger
from playwright.sync_api import Locator, Page, sync_playwright

from benchmark.comparison.tables import Table
from ebaml.core.ebm_classes import ExplainableBoostingClassifier

# the clicks that choose each tool in the menu of the page, without the button that applies it
TOOLS: Mapping[str, tuple[str, ...]] = {
    "increasing": ("icon-increasing",),
    "decreasing": ("icon-decreasing",),
    "interpolate": ("icon-interpolate", "icon-inplace"),
    "regression": ("icon-interpolate", "icon-regression"),
    "align left": ("icon-merge",),
    "align mean": ("icon-merge", "icon-merge-average"),
    "align right": ("icon-merge", "icon-merge-right"),
    "delete": ("icon-delete",),
}
# GAM Changer computes its metrics on at most 5000 samples in real time, as its paper says
MOST_SAMPLES = 1000
MARGIN_PIXELS = 2
MIDDLE_PIXELS = 90
SETTLE_MILLISECONDS = 350
TIMEOUT_MILLISECONDS = 8000


@attrs.frozen
class SavedEdit:
    """The newest commit of a ``.gamchanger`` file.

    Attributes
    ----------
    path: Path
        The file.
    description: str
        The description that GAM Changer wrote, with the number and the range of the selected bins.
    scores: list[float]
        The score of each bin of the edited feature, from left to right.
    places: list[float]
        The left edge of each bin.

    """

    path: Path
    description: str
    scores: list[float]
    places: list[float]


def write_page(model: ExplainableBoostingClassifier, samples: Table, path: Path) -> None:
    """Write the page of a model.

    Parameters
    ----------
    model: ExplainableBoostingClassifier
        The model to edit.
    samples: Table
        The rows that the page computes its metrics on.
    path: Path
        The HTML file.

    """
    # the package escapes the page for the srcdoc attribute of a notebook frame
    page = gamchanger._make_html(  # ruff: ignore[private-member-access] -- the public visualize only shows the page in a notebook
        model,
        samples.rows[:MOST_SAMPLES],
        samples.labels[:MOST_SAMPLES],
        resort_categorical=False,
    )
    path.write_text(html.unescape(page), encoding="utf-8")


@contextlib.contextmanager
def browser_page() -> Generator[Page, None, None]:
    """Open a headless Chromium.

    Yields
    ------
    Page
        A blank page. ``CHROMIUM_PATH`` names another browser than the one that Playwright installs.

    """
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
        page = browser.new_page(viewport={"width": 1200, "height": 800})
        page.set_default_timeout(TIMEOUT_MILLISECONDS)
        try:
            yield page
        finally:
            browser.close()


def _box(locator: Locator) -> tuple[float, float, float, float]:
    box = locator.bounding_box()
    if box is None:
        msg = "GAM Changer shows no graph to select on."
        raise RuntimeError(msg)
    return box["x"], box["y"], box["width"], box["height"]


def _drag(page: Page, span: tuple[float, float]) -> None:
    """Select the bins under a part of the width of the graph."""
    page.click("#toggle-button-select")
    left, top, width, height = _box(page.locator("g.brush .overlay").first)
    start, stop = (left + MARGIN_PIXELS + share * (width - 2 * MARGIN_PIXELS) for share in span)
    page.mouse.move(start, top + MARGIN_PIXELS)
    page.mouse.down()
    # d3 needs a move between the press and the release
    page.mouse.move((start + stop) / 2, top + MIDDLE_PIXELS)
    page.mouse.move(stop, top + height - 1)
    page.mouse.up()
    page.wait_for_timeout(SETTLE_MILLISECONDS)


def _read(path: Path) -> SavedEdit:
    commit = msgspec.json.decode(path.read_bytes())["historyList"][-1]
    # the bins are a linked list that starts at the point 0
    points, point_id, places, scores = commit["state"]["pointData"], "0", [], []
    while point_id is not None:
        point = points[point_id]
        places.append(float(point["x"]))
        scores.append(float(point["y"]))
        # the last point has the id null or 0 on its right
        point_id = str(point["rightPointID"]) if point["rightPointID"] else None
    return SavedEdit(path, commit["description"], scores, places)


@attrs.frozen
class PageRequest:
    """One edit to make in the page.

    Attributes
    ----------
    document: Path
        The file of ``write_page``.
    feature: int
        The position of the feature.
    tool: str
        A key of ``TOOLS``.
    span: tuple[float, float]
        The start and the end of the selection, as shares of the width of the graph.
    target: Path
        The ``.gamchanger`` file to write.

    """

    document: Path
    feature: int
    tool: str
    span: tuple[float, float]
    target: Path


def make_edit(page: Page, request: PageRequest) -> SavedEdit:
    """Make one edit by mouse, and save it.

    Parameters
    ----------
    page: Page
        The browser page.
    request: PageRequest
        The edit.

    Returns
    -------
    SavedEdit
        The commit that the page saved.

    """
    page.goto(request.document.as_uri())
    page.wait_for_selector("g.brush .overlay")
    page.select_option("#feature-select", str(request.feature))
    page.wait_for_timeout(SETTLE_MILLISECONDS)
    _drag(page, request.span)
    for icon in (*TOOLS[request.tool], "icon-check"):
        page.locator(f".context-menu-container .{icon}:visible").first.click()
        page.wait_for_timeout(SETTLE_MILLISECONDS)
    page.get_by_text("History", exact=True).first.click()
    # GAM Changer saves a file only after the person confirms each commit
    page.locator(".commit .checkbox-box:not(.hidden)").first.click()
    with page.expect_download() as download:
        page.locator("[data-icon=save]").first.click()
    download.value.save_as(request.target)
    return _read(request.target)
