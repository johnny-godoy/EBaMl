"""Write the tables of the page "Why not another tool?" from the committed results of the comparison benchmark.

``scripts/docs/build.py`` calls ``write_tables`` before each build. The files go to ``docs/generated/``, which is
gitignored, and the page includes them with ``--8<--``. So a new run of a suite changes the numbers of the page, and
nobody copies a number by hand. ``benchmark/comparison/results/pending.json`` names the suites that are work in
progress, and each table shows the reason under its numbers.
"""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import attrs
import msgspec
from benchmark.comparison.jobs import RESULTS_DIR, Estimate, read_pending

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "docs" / "generated"
NO_VALUE = "none"
# the names of the questions of the chat suite that ask for a number of rows
COUNTING = ("count rows", "count predictions")
# the monotone rules cover the values from 0 up, and HELOC codes a missing record as a negative number
CODED_DATASET = "heloc"


@attrs.frozen
class _Recourse:
    """One method on one dataset of the suites ``recourse`` and ``model_kinds``."""

    dataset: str
    scenario: str
    method: str
    people: int
    solved: int
    shortest: int
    median_seconds: float
    refit_share: Estimate | None = None


@attrs.frozen
class _Reasons:
    """One method on one dataset of the suite ``reasons``."""

    dataset: str
    method: str
    size: Estimate | None
    guaranteed: Estimate | None
    same_size_guaranteed: Estimate | None


@attrs.frozen
class _GraphText:
    kind: str
    tool: str
    terms: int
    written: int
    tokens: Estimate | None
    mean_error: Estimate | None


@attrs.frozen
class _GraphTexts:
    summaries: list[_GraphText]


@attrs.frozen
class _PageEdit:
    difference: float | None


@attrs.frozen
class _Repair:
    dataset: str
    method: str
    auc: float
    flipped: float
    codes_moved: float


@attrs.frozen
class _Editing:
    page_edits: list[_PageEdit]
    repairs: list[_Repair]


@attrs.frozen
class _AdviceScore:
    method: str
    people: int
    flips: Estimate | None


@attrs.frozen
class _Advice:
    summaries: list[_AdviceScore]


@attrs.frozen
class _QuizScore:
    source: str
    correct: Estimate | None
    wrong: Estimate | None


@attrs.frozen
class _Descriptions:
    summaries: list[_QuizScore]


@attrs.frozen
class _ChatScore:
    kind: str
    asked: int
    right: int


@attrs.frozen
class _Conversation:
    summaries: list[_ChatScore]


@attrs.frozen
class _Task:
    task: str
    scores: dict[str, float]
    seconds: dict[str, float]


def _read[Record](suite: str, record: type[Record], directory: Path) -> Record:
    return msgspec.json.decode((directory / f"{suite}.json").read_bytes(), type=record)


def _seconds(value: float) -> str:
    return f"{value:.1f}" if value >= 1 else f"{value:.2f}"


def _range(values: Sequence[float], show: Callable[[float], str]) -> str:
    """Write the lowest and the highest value.

    Returns
    -------
    str
        One value if both look the same.

    """
    low, high = show(min(values)), show(max(values))
    return low if low == high else f"{low} to {high}"


def _percent(value: float) -> str:
    return f"{100 * value:.0f} %"


def _means(estimates: Sequence[Estimate | None]) -> list[float]:
    return [estimate.mean for estimate in estimates if estimate is not None]


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines) + "\n"


def _with_status(text: str, suites: Sequence[str], directory: Path) -> str:
    """Add a note for each suite of a table that is work in progress.

    Returns
    -------
    str
        The text, with one paragraph for each such suite.

    """
    pending = read_pending(directory)
    notes = [f"\n**Work in progress.** {pending[suite].reason}\n" for suite in suites if suite in pending]
    return text + "".join(notes)


def recourse_table(directory: Path = RESULTS_DIR) -> str:
    """Compare the recourse plans of EBaMl, GAM Coach and DiCE.

    Parameters
    ----------
    directory: Path
        The directory of the results.

    Returns
    -------
    str
        A Markdown table.

    """
    rows = _read("recourse", list[_Recourse], directory)
    kinds = _read("model_kinds", list[_Recourse], directory)
    methods = ("ebaml", "gam-coach", "dice-genetic")

    def line(
        measure: str,
        source: Sequence[_Recourse],
        scenario: str | None,
        show: Callable[[Sequence[_Recourse]], str],
    ) -> list[str]:
        chosen = [row for row in source if scenario in {None, row.scenario}]
        return [measure, *(show([row for row in chosen if row.method == method]) for method in methods)]

    def count(field: Callable[[_Recourse], int]) -> Callable[[Sequence[_Recourse]], str]:
        return lambda own: f"{sum(map(field, own))} of {sum(row.people for row in own)}"

    def times(own: Sequence[_Recourse]) -> str:
        return _range([row.median_seconds for row in own], _seconds)

    def refits(own: Sequence[_Recourse]) -> str:
        return _range(_means([row.refit_share for row in own]), _percent)

    return _table(
        ["Measure", "EBaMl", "GAM Coach", "DiCE (genetic)"],
        [
            line("People with a valid plan, six datasets", rows, "one-plan", count(lambda row: row.solved)),
            line(
                "... at most 1 % longer than the shortest plan of any tool",
                rows,
                "one-plan",
                count(lambda row: row.shortest),
            ),
            line("... the same, for models with pair terms", rows, "pair-terms", count(lambda row: row.shortest)),
            line("Refitted models that still accept a plan, by dataset", rows, "one-plan", refits),
            line("Median seconds for one plan, by dataset", rows, "one-plan", times),
            line("Median seconds for five plans, by dataset", rows, "five-plans", times),
            line("Valid plans, regressors", kinds, "regression", count(lambda row: row.solved)),
            line("Valid plans, a multiclass model", kinds, "multiclass", count(lambda row: row.solved)),
        ],
    ).replace("0 of 0", NO_VALUE)


def reasons_table(directory: Path = RESULTS_DIR) -> str:
    """Compare the features that each tool names as the reason of a prediction.

    Parameters
    ----------
    directory: Path
        The directory of the results.

    Returns
    -------
    str
        A Markdown table.

    """
    rows = _read("reasons", list[_Reasons], directory)

    def own(method: str) -> list[_Reasons]:
        return [row for row in rows if row.method == method]

    lines = [
        [
            label,
            _range(_means([row.size for row in own(method)]), "{:.1f}".format),
            _range(_means([row.guaranteed for row in own(method)]), _percent),
        ]
        for method, label in (("ebaml", "EBaMl, sufficient reason"), ("anchors", "Anchors, rule"))
    ]
    lines += [
        [
            f"{label}, top of the ranking",
            "as many as EBaMl",
            _range(_means([row.same_size_guaranteed for row in own(method)]), _percent),
        ]
        for method, label in (("interpretml", "InterpretML"), ("shap", "SHAP"), ("lime", "LIME"))
    ]
    header = ["Tool", "Mean number of named features, by dataset", "People whose class these features fix, by dataset"]
    return _table(header, lines)


def editing_table(directory: Path = RESULTS_DIR) -> str:
    """Show how the edits and the repairs of EBaMl agree with the other tools.

    Parameters
    ----------
    directory: Path
        The directory of the results.

    Returns
    -------
    str
        A Markdown table.

    """
    data = _read("editing", _Editing, directory)
    differences = [edit.difference for edit in data.page_edits if edit.difference is not None]
    repairs = {repair.method: repair for repair in data.repairs if repair.dataset == CODED_DATASET}
    ebaml, interpretml = repairs["ebaml"], repairs["interpretml-monotonize"]
    return _table(
        ["Measure", "EBaMl", "Other tool"],
        [
            [
                f"Largest difference of a score, {len(differences)} equal edits",
                f"{max(differences):.4f}",
                "GAM Changer, whose file rounds to 0.0001",
            ],
            ["AUC after a repair, HELOC", f"{ebaml.auc:.3f}", f"{interpretml.auc:.3f}, `monotonize` of InterpretML"],
            [
                "People whose class the repair changes, HELOC",
                f"{ebaml.flipped:.1%}".replace("%", " %"),
                f"{interpretml.flipped:.1%}".replace("%", " %") + ", `monotonize`",
            ],
            [
                "Largest move of the score of a missing-value code, HELOC",
                f"{ebaml.codes_moved:.2f}",
                f"{interpretml.codes_moved:.2f}, `monotonize`",
            ],
        ],
    )


def graph_text_table(directory: Path = RESULTS_DIR) -> str:
    """Compare the graph texts of EBaMl and TalkToEBM.

    Parameters
    ----------
    directory: Path
        The directory of the results.

    Returns
    -------
    str
        A Markdown table.

    """
    rows = _read("graph_texts", _GraphTexts, directory).summaries

    def line(measure: str, kind: str, show: Callable[[_GraphText], str]) -> list[str]:
        own = {row.tool: row for row in rows if row.kind == kind}
        return [measure, *(show(own[tool]) for tool in ("ebaml", "ebaml-strict", "talktoebm"))]

    def tokens(row: _GraphText) -> str:
        return NO_VALUE if row.tokens is None else f"{row.tokens.mean:.0f}"

    def error(row: _GraphText) -> str:
        return NO_VALUE if row.mean_error is None else f"{100 * row.mean_error.mean:.2f} %"

    def written(row: _GraphText) -> str:
        return f"{row.written} of {row.terms}"

    return _table(
        ["Measure", "EBaMl, default", "EBaMl, strict budget", "TalkToEBM"],
        [
            line("Mean tokens of a graph, binary classifiers", "binary", tokens),
            line("Mean error of the text, binary classifiers", "binary", error),
            line("Pair terms with a text", "pair", written),
            line("Multiclass terms with a text", "multiclass", written),
        ],
    )


def descriptions_table(directory: Path = RESULTS_DIR) -> str:
    """Compare what a reader learns from the descriptions of EBaMl and TalkToEBM.

    Parameters
    ----------
    directory: Path
        The directory of the results.

    Returns
    -------
    str
        A Markdown table, or only the reason if the suite has no result.

    """
    if not (directory / "descriptions.json").exists():
        return _with_status("", ["descriptions"], directory)
    scores = {row.source: row for row in _read("descriptions", _Descriptions, directory).summaries}
    labels = {
        "ebaml": "Description of EBaMl",
        "talktoebm": "Description of TalkToEBM",
        "graph text": "Graph text itself",
        "nothing": "No description",
    }
    lines = [
        [label, *(_range(_means([found]), _percent) for found in (scores[source].correct, scores[source].wrong))]
        for source, label in labels.items()
    ]
    table = _table(["The reader gets", "Right answers", "Wrong answers"], lines)
    return _with_status(table, ["descriptions"], directory)


def advice_table(directory: Path = RESULTS_DIR) -> str:
    """Compare the recourse that EBaMl puts in words with an LLM alone.

    Parameters
    ----------
    directory: Path
        The directory of the results.

    Returns
    -------
    str
        A Markdown table.

    """
    rows = _read("advice", _Advice, directory).summaries
    labels = {
        "ebaml-facts": "Facts of EBaMl, with no LLM",
        "ebaml": "Words of EBaMl, read by a second LLM",
        "llm-alone": "The same LLM alone, with every graph",
    }
    lines = []
    for method, label in labels.items():
        own = [row for row in rows if row.method == method]
        valid = sum(round(row.flips.mean * row.people) for row in own if row.flips is not None)
        lines.append([label, f"{valid} of {sum(row.people for row in own)}"])
    return _with_status(_table(["The plan comes from", "People with a valid plan"], lines), ["advice"], directory)


def conversation_table(directory: Path = RESULTS_DIR) -> str:
    """Show which questions the chat of EBaMl answers.

    Parameters
    ----------
    directory: Path
        The directory of the results.

    Returns
    -------
    str
        A Markdown table.

    """
    rows = _read("conversation", _Conversation, directory).summaries
    counting = [row for row in rows if row.kind in COUNTING]
    reasons = [row for row in rows if row.kind == "sufficient reason"]
    others = [row for row in rows if row not in counting and row not in reasons]
    lines = [
        [label, f"{sum(row.right for row in own)} of {sum(row.asked for row in own)}"]
        for label, own in (
            ("Predictions, contributions, changes, pair terms and accuracy", others),
            ("Sufficient reasons", reasons),
            ("Numbers of rows or of predictions", counting),
        )
    ]
    return _with_status(_table(["Questions about", "Right answers"], lines), ["conversation"], directory)


def accuracy_table(directory: Path = RESULTS_DIR) -> str:
    """Compare the accuracy of an EBM with other models.

    Parameters
    ----------
    directory: Path
        The directory of the results.

    Returns
    -------
    str
        A Markdown table.

    """
    tasks = _read("fit_quality", list[_Task], directory)
    labels = {"xgboost": "XGBoost", "random-forest": "Random forest", "linear": "Linear model"}
    fit_seconds = sum(task.seconds["ebm"] for task in tasks)

    def wins(model: str, other: str) -> str:
        return f"{sum(task.scores[model] > task.scores[other] for task in tasks)} of {len(tasks)}"

    lines = [
        [
            label,
            wins("ebm", other),
            wins("ebm-main-effects", other),
            f"{fit_seconds / sum(task.seconds[other] for task in tasks):,.0f} times as long",
        ]
        for other, label in labels.items()
    ]
    header = ["Other model", "Tasks that the EBM wins", "... with main effects only", "Fit time of the EBM"]
    return _table(header, lines)


def pending_list(directory: Path = RESULTS_DIR) -> str:
    """List the suites that are work in progress.

    Parameters
    ----------
    directory: Path
        The directory of the results.

    Returns
    -------
    str
        A Markdown list, or a sentence if no suite is work in progress.

    """
    states = {True: "to be measured again", False: "no result yet"}
    lines = [
        f"- **`{suite}`, {states[entry.measured]}.** {entry.reason}\n"
        for suite, entry in sorted(read_pending(directory).items())
    ]
    return "".join(lines) or "Each suite has a result for the current version of EBaMl.\n"


# The name of each file, and the function that makes its text. Zensical makes a page of each ``.md`` file of ``docs/``,
# so the tables are ``.txt`` files.
TABLES: Mapping[str, Callable[[Path], str]] = {
    "comparison-recourse.txt": recourse_table,
    "comparison-reasons.txt": reasons_table,
    "comparison-editing.txt": editing_table,
    "comparison-graph-texts.txt": graph_text_table,
    "comparison-descriptions.txt": descriptions_table,
    "comparison-advice.txt": advice_table,
    "comparison-conversation.txt": conversation_table,
    "comparison-accuracy.txt": accuracy_table,
    "comparison-pending.txt": pending_list,
}


def write_tables(output: Path = OUTPUT_DIR, results: Path = RESULTS_DIR) -> list[Path]:
    """Write each table.

    Parameters
    ----------
    output: Path
        The directory of the tables.
    results: Path
        The directory of the results.

    Returns
    -------
    list[Path]
        The files.

    """
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, make in TABLES.items():
        path = output / name
        path.write_text(make(results), encoding="utf-8")
        paths.append(path)
    return paths
