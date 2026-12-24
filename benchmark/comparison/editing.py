"""The comparison of the edits: EBaMl against the real GAM Changer page, and a repair against a new fit.

The first part makes the same edit twice. A headless browser makes it in GAM Changer with the mouse, and EBaMl makes it
in code on the bins that GAM Changer selected. The part compares the scores, and it checks that EBaMl reads the file of
GAM Changer as the ``gamchanger`` package does.

The second part repairs a model that breaks the monotone rules of its domain. It compares the repair of EBaMl with
``monotonize`` of InterpretML and with a new fit under ``monotone_constraints``.
"""

import copy
import functools
import itertools
import re
import tempfile
import time
import typing
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import attrs
import msgspec
import numpy as np
import numpy.typing as npt
from gamchanger import gamchanger
from playwright.sync_api import Page
from sklearn.metrics import log_loss, roc_auc_score

from benchmark.comparison.datasets import load
from benchmark.comparison.gamchanger_page import TOOLS, PageRequest, SavedEdit, browser_page, make_edit, write_page
from benchmark.comparison.jobs import attempt, run_jobs, write_results
from benchmark.comparison.models import fit_job, fit_jobs, fitted
from benchmark.comparison.tables import SEED, Split, split
from ebaml import (
    Align,
    Bins,
    Edit,
    EditSession,
    FitLine,
    Interpolate,
    Monotone,
    Monotonize,
    SetScores,
    ValueInterval,
    apply_gamchanger,
    check_constraints,
    load_gamchanger,
)
from ebaml.core.ebm_classes import ExplainableBoostingClassifier

PAGE_DATASETS = ("diabetes", "german", "compas", "heloc", "lending-club", "taiwan")
FEATURES = 4
ROUNDING = 1e-4
# the selection leaves the two ends out, so that every tool has a neighbour bin on each side
SPAN = (0.2, 0.8)
_BIN_COUNT = re.compile(r"(\d+) bins? \((-?[\d.]+) <= x")

EDITS: Mapping[str, Callable[[str, Bins], Edit]] = {
    "increasing": lambda feature, bins: Monotonize(feature, "increasing", bins),
    "decreasing": lambda feature, bins: Monotonize(feature, "decreasing", bins),
    "interpolate": Interpolate,
    "regression": FitLine,
    # GAM Changer aligns to the first or the last selected bin, and Align to the bin outside the selection. So the
    # selection of ebaml leaves that bin out.
    "align left": lambda feature, bins: Align(feature, Bins(bins.first + 1, bins.last), "left"),
    "align mean": lambda feature, bins: Align(feature, bins, "mean"),
    "align right": lambda feature, bins: Align(feature, Bins(bins.first, bins.last - 1), "right"),
    "delete": lambda feature, bins: SetScores(feature, bins, 0.0),
}

# the same tools with the selection of GAM Changer, to measure how much the two meanings of "left" and "right" differ
SAME_SELECTION: Mapping[str, Callable[[str, Bins], Edit]] = {
    **EDITS,
    "align left": lambda feature, bins: Align(feature, bins, "left"),
    "align right": lambda feature, bins: Align(feature, bins, "right"),
}

# 1 if the favourable outcome must not get less likely as the feature grows, and -1 for the opposite. The rules of heloc
# follow the monotonicity column of the data dictionary of the FICO challenge. The other rules are our reading of the
# domain, and a person who owns the model would write their own.
RULES: Mapping[str, Mapping[str, int]] = {
    "heloc": {
        "ExternalRiskEstimate": 1,
        "MSinceOldestTradeOpen": 1,
        "MSinceMostRecentTradeOpen": 1,
        "AverageMInFile": 1,
        "NumSatisfactoryTrades": 1,
        "NumTrades60Ever2DerogPubRec": -1,
        "NumTrades90Ever2DerogPubRec": -1,
        "PercentTradesNeverDelq": 1,
        "MSinceMostRecentDelq": 1,
        "NumTradesOpeninLast12M": -1,
        "MSinceMostRecentInqexcl7days": 1,
        "NumInqLast6M": -1,
        "NumInqLast6Mexcl7days": -1,
        "NetFractionRevolvingBurden": -1,
        "NetFractionInstallBurden": -1,
        "NumBank2NatlTradesWHighUtilization": -1,
    },
    "diabetes": {"Glucose": -1, "BMI": -1, "DiabetesPedigreeFunction": -1},
    "lending-club": {"int_rate": -1, "annual_inc": 1, "dti": -1},
    "compas": {"priors_count": -1, "age": 1},
}
# a negative value in heloc is a code for a missing record, so the rules start at 0
LOWEST_RULED_VALUE = 0.0
TOLERANCE = 1e-9


@attrs.frozen
class PageEdit:
    """One edit that both tools made.

    Attributes
    ----------
    dataset: str
        The dataset.
    feature: str
        The feature.
    tool: str
        The tool of GAM Changer.
    bins: int
        The number of selected bins.
    largest_change: float
        The largest change of a score by GAM Changer.
    difference: float
        The largest difference between the scores of the two tools, after ebaml adapts the selection to the meaning
        of the tool.
    same_selection_difference: float | None
        The largest difference when ebaml takes the bins that GAM Changer selected as they are. ``None`` if ebaml
        rejects the edit, because an alignment needs a bin outside the selection.
    read_difference: float
        The largest difference between the log-odds of ``apply_gamchanger`` and of ``get_edited_model`` on test rows.
    page_seconds: float
        The time in the browser, with the waits for the page.
    ebaml_seconds: float
        The time of ``EditSession.apply``.
    error: str
        The text of an error, or an empty text.

    """

    dataset: str
    feature: str
    tool: str
    bins: int = 0
    largest_change: float = 0.0
    difference: float = 0.0
    same_selection_difference: float | None = None
    read_difference: float = 0.0
    page_seconds: float = 0.0
    ebaml_seconds: float = 0.0
    error: str = ""


def _selected(description: str, places: Sequence[float], changed: npt.NDArray[np.int_]) -> Bins:
    """Find the bins that GAM Changer selected, from the text of its commit.

    The text gives the number of bins and rounds the first value to two decimals, so several narrow bins can fit it. The
    selection also holds every bin that the edit changed, and that leaves the right one.

    Returns
    -------
    Bins
        The selection, as real bins that count from 0.

    Raises
    ------
    ValueError
        If the text names no range.

    """
    found = _BIN_COUNT.search(description)
    if found is None:
        msg = f"GAM Changer names no range of bins: {description}"
        raise ValueError(msg)
    count = int(found[1])
    distances = np.abs(np.asarray(places) - float(found[2]))
    if len(changed):
        starts = np.arange(len(places))
        distances[(starts > changed.min()) | (starts + count - 1 < changed.max())] = np.inf
    first = int(np.argmin(distances))
    return Bins(first, first + count - 1)


def _changed(edit: SavedEdit, saved: Sequence[SavedEdit], original: npt.NDArray[np.float64]) -> npt.NDArray[np.int_]:
    """Find the bins that any edit of the same selection changed.

    The mouse makes the same selection for almost every tool, so each edit helps to find its bins. A selection that is
    one bin off names another range in its text, and it must not help.

    Returns
    -------
    npt.NDArray[np.int_]
        The positions of the bins.

    """
    named = _BIN_COUNT.search(edit.description)
    alike = [
        np.abs(np.asarray(other.scores) - original) > ROUNDING
        for other in saved
        if named is not None and (found := _BIN_COUNT.search(other.description)) and found[0] == named[0]
    ]
    return np.flatnonzero(np.any(alike, axis=0)) if alike else np.array([], dtype=int)


@attrs.frozen
class _Bench:
    """The model of one dataset, open in both tools."""

    name: str
    data: Split
    model: ExplainableBoostingClassifier
    page: Page
    folder: Path

    def edits(self, feature: str) -> list[PageEdit]:
        """Make every edit of a feature in both tools.

        Parameters
        ----------
        feature: str
            The feature.

        Returns
        -------
        list[PageEdit]
            One comparison for each tool.

        """
        position = self.data.training.names.index(feature)
        original = np.asarray(self.model.term_scores_[position][1:-1], dtype=float)
        made = {tool: attempt(functools.partial(self._in_page, position, tool)) for tool in TOOLS}
        results = []
        for tool, found in made.items():
            if found.result is None:
                results.append(PageEdit(self.name, feature, tool, error=f"{found.error}: {found.detail}"[:300]))
                continue
            changed = _changed(found.result, [other.result for other in made.values() if other.result], original)
            selection = _selected(found.result.description, found.result.places, changed)
            compared = attempt(functools.partial(self._compare, feature, tool, found.result, selection))
            failed = PageEdit(self.name, feature, tool, error=f"{compared.error}: {compared.detail}"[:300])
            results.append(attrs.evolve(compared.result or failed, page_seconds=found.seconds))
        return results

    def _in_page(self, position: int, tool: str) -> SavedEdit:
        target = self.folder / f"{position}-{tool.replace(' ', '-')}.gamchanger"
        return make_edit(self.page, PageRequest(self.folder / "page.html", position, tool, SPAN, target))

    def _compare(self, feature: str, tool: str, saved: SavedEdit, selection: Bins) -> PageEdit:
        position = self.data.training.names.index(feature)
        original = self.model.term_scores_[position][1:-1]
        own = attempt(lambda: self._scores_after(EDITS[tool](feature, selection), position))
        same = attempt(lambda: self._scores_after(SAME_SELECTION[tool](feature, selection), position)).result
        theirs = np.asarray(saved.scores)
        if own.result is None:
            return PageEdit(self.name, feature, tool, error=f"{own.error}: {own.detail}"[:300])
        return PageEdit(
            self.name,
            feature,
            tool,
            bins=selection.last - selection.first + 1,
            largest_change=float(np.abs(theirs - original).max()),
            difference=float(np.abs(theirs - own.result).max()),
            same_selection_difference=None if same is None else float(np.abs(theirs - same).max()),
            read_difference=self._read_difference(saved.path),
            ebaml_seconds=own.seconds,
        )

    def _scores_after(self, edit: Edit, position: int) -> npt.NDArray[np.float64]:
        session = EditSession(self.model)
        session.apply(edit, "the same edit as in GAM Changer")
        return np.asarray(session.model.term_scores_[position][1:-1], dtype=float)

    def _read_difference(self, path: Path) -> float:
        """Read the file with both packages, and compare the predictions.

        Returns
        -------
        float
            The largest difference of the log-odds on the test rows.

        """
        session = EditSession(self.model)
        apply_gamchanger(session, load_gamchanger(path, self.model))
        theirs = gamchanger.get_edited_model(self.model, msgspec.json.decode(path.read_bytes()))
        rows = self.data.test.rows
        return float(np.abs(session.model.decision_function(rows) - theirs.decision_function(rows)).max())


def _compare(bench: _Bench) -> list[PageEdit]:
    names, importances = bench.data.training.names, bench.model.term_importances()
    ranked = sorted(bench.data.training.continuous, key=lambda feature: -float(importances[names.index(feature)]))
    return list(itertools.chain.from_iterable(bench.edits(feature) for feature in ranked[:FEATURES]))


def page_job(name: str) -> list[PageEdit]:
    """Make the edits of one dataset in both tools.

    Parameters
    ----------
    name: str
        The dataset.

    Returns
    -------
    list[PageEdit]
        One result for each feature and tool.

    """
    warnings.filterwarnings("ignore")
    data = split(load(name))
    model = fitted(name, data)
    with tempfile.TemporaryDirectory() as folder, browser_page() as page:
        write_page(model, data.test, Path(folder) / "page.html")
        return _compare(_Bench(name, data, model, page, Path(folder)))


@attrs.frozen
class Repair:
    """One way to get a model that keeps the rules.

    Attributes
    ----------
    dataset: str
        The dataset.
    method: str
        The method.
    rules: int
        The number of rules.
    broken: int
        The rules that the model breaks on the values from 0 up.
    auc: float
        The area under the ROC curve on the test rows.
    loss: float
        The log loss on the test rows.
    moved: float
        The mean absolute change of the log-odds of a test row, against the original model.
    codes_moved: float
        The largest change of a score of a bin below 0, which holds the codes of missing records.
    flipped: float
        The share of the test rows whose class changes.
    seconds: float
        The time of the repair or of the fit.

    """

    dataset: str
    method: str
    rules: int
    broken: int
    auc: float
    loss: float
    moved: float
    codes_moved: float
    flipped: float
    seconds: float


type _Fixer = Callable[[ExplainableBoostingClassifier, Split, Mapping[str, int]], ExplainableBoostingClassifier]


def _constraints(rules: Mapping[str, int]) -> list[Monotone]:
    directions = {1: "increasing", -1: "decreasing"}
    selection = ValueInterval(low=LOWEST_RULED_VALUE)
    return [Monotone(feature, directions[sign], selection) for feature, sign in rules.items()]


def _keep(
    model: ExplainableBoostingClassifier,
    _data: Split,
    _rules: Mapping[str, int],
) -> ExplainableBoostingClassifier:
    return model


def _ebaml(
    model: ExplainableBoostingClassifier,
    _data: Split,
    rules: Mapping[str, int],
) -> ExplainableBoostingClassifier:
    session = EditSession(model)
    for violation in check_constraints(model, _constraints(rules), tolerance=TOLERANCE):
        session.apply(violation.repair, violation.description)
    # the model is a classifier, as the one that the session started from
    return typing.cast("ExplainableBoostingClassifier", session.model)


def _interpretml(
    model: ExplainableBoostingClassifier,
    _data: Split,
    rules: Mapping[str, int],
) -> ExplainableBoostingClassifier:
    repaired = copy.deepcopy(model)
    for feature, sign in rules.items():
        repaired.monotonize(feature, increasing=sign == 1)
    return repaired


def _refit(
    model: ExplainableBoostingClassifier,
    data: Split,
    rules: Mapping[str, int],
) -> ExplainableBoostingClassifier:
    constrained = ExplainableBoostingClassifier(
        feature_names=data.training.names,
        feature_types=model.feature_types_in_,
        interactions=0,
        random_state=SEED,
        n_jobs=1,
        monotone_constraints=[rules.get(name, 0) for name in data.training.names],
    )
    return constrained.fit(data.training.rows, data.training.labels)


FIXERS: Mapping[str, _Fixer] = {
    "original": _keep,
    "ebaml": _ebaml,
    "interpretml-monotonize": _interpretml,
    "interpretml-refit": _refit,
}


def _code_scores(model: ExplainableBoostingClassifier, feature: str) -> npt.NDArray[np.float64]:
    """Read the scores of the bins below 0.

    Returns
    -------
    npt.NDArray[np.float64]
        One score for each code -9, -8 and -7 of a missing record, on a grid of the values below 0.

    """
    position = model.feature_names_in_.index(feature)
    # a cut belongs to the bin on its right
    bins = np.searchsorted(model.bins_[position][0], np.arange(-9.0, 0.0), side="right") + 1
    return np.asarray(model.term_scores_[position][bins], dtype=float)


def repair_job(job: tuple[str, str]) -> Repair:
    """Repair the model of one dataset with one method.

    Parameters
    ----------
    job: tuple[str, str]
        The dataset and the key of ``FIXERS``.

    Returns
    -------
    Repair
        The scores of the repaired model.

    """
    warnings.filterwarnings("ignore")
    name, method = job
    data = split(load(name))
    model, rules = fitted(name, data), RULES[name]
    start = time.perf_counter()
    repaired = FIXERS[method](model, data, rules)
    seconds = time.perf_counter() - start
    before, after = (fit.decision_function(data.test.rows) for fit in (model, repaired))
    probabilities = repaired.predict_proba(data.test.rows)[:, 1]
    coded = [feature for feature in rules if float(data.training.rows[:, data.training.names.index(feature)].min()) < 0]
    moves = [np.abs(_code_scores(model, feature) - _code_scores(repaired, feature)).max() for feature in coded]
    return Repair(
        dataset=name,
        method=method,
        rules=len(rules),
        broken=len(check_constraints(repaired, _constraints(rules), tolerance=TOLERANCE)),
        auc=float(roc_auc_score(data.test.labels, probabilities)),
        loss=float(log_loss(data.test.labels, probabilities)),
        moved=float(np.abs(after - before).mean()),
        codes_moved=float(max(moves, default=0.0)),
        flipped=float(np.mean((after > 0) != (before > 0))),
        seconds=seconds,
    )


@attrs.frozen
class Results:
    """The results of both parts."""

    page_edits: list[PageEdit]
    repairs: list[Repair]


def run(*, workers: int = 4, progress: bool = True) -> None:
    """Run the suite, and write its results.

    Parameters
    ----------
    workers: int
        The number of processes.
    progress: bool
        Whether to show a progress bar.

    """
    run_jobs(fit_job, fit_jobs(PAGE_DATASETS), workers=workers, progress=progress)
    edits = run_jobs(page_job, PAGE_DATASETS, workers=workers, progress=progress)
    repairs = run_jobs(repair_job, list(itertools.product(RULES, FIXERS)), workers=workers, progress=progress)
    write_results("editing", Results(list(itertools.chain.from_iterable(edits)), repairs))
