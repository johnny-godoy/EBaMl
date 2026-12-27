"""The comparison of the graph texts: what an LLM gets to read from TalkToEBM and from EBaMl.

Both tools write a graph as text and merge bins until the text fits a token budget. This suite sends every term of real
models through both, with the default options, and checks three things: whether the tool writes a text at all, how many
tokens the text has in the tokenizer of GPT-4, and how far the graph in the text is from the graph in the model.
"""

import itertools
import os
import re
import warnings
from collections.abc import Mapping, Sequence

import attrs
import msgspec
import numpy as np
import numpy.typing as npt
import tiktoken

from benchmark.comparison.datasets import load
from benchmark.comparison.fit_quality import read_task
from benchmark.comparison.jobs import Estimate, attempt, estimate, run_jobs, write_results
from benchmark.comparison.models import fit_job, fit_jobs, fitted
from benchmark.comparison.tables import SEED, split
from ebaml import EBMGraph, PairGraph, PairTextOptions, check_token_budget
from ebaml.core.custom_types import BudgetLevel
from ebaml.core.ebm_classes import ExplainableBoostingClassifier, ExplainableBoostingRegressor

# t2ebm makes an OpenAI client on import. This suite sends no request, so any text serves as the key.
os.environ.setdefault("OPENAI_API_KEY", "unused")

from t2ebm import graphs as t2ebm_graphs

MAX_TOKENS = 3000
OVERBUDGET_PERCENT = 50
PAIRS = 5
FIT_ROWS = 4000
MAIN_EFFECT_DATASETS = ("german", "adult", "lending-club", "taiwan", "heloc", "compas", "diabetes")
PAIR_DATASETS = ("german", "compas", "diabetes")
REGRESSION_TASKS = ("reg_num/abalone", "reg_num/Bike_Sharing_Demand", "reg_num/house_sales")
MULTICLASS_TASK = "reg_num/wine_quality"
# a wine is bad up to 5, medium at 6, and good from 7
QUALITY_CUTS = (6, 7)
TOOLS = ("ebaml", "ebaml-strict", "ebaml-counted", "talktoebm")

type Model = ExplainableBoostingClassifier | ExplainableBoostingRegressor


@attrs.frozen
class TermText:
    """The text that one tool wrote for one term.

    Attributes
    ----------
    model: str
        The model, as the kind and the dataset.
    kind: str
        The kind of the term: ``binary``, ``regression``, ``multiclass`` or ``pair``.
    term: str
        The term.
    bins: int
        The number of real bins of the term in the model.
    tool: str
        The tool.
    tokens: int | None
        The tokens of the text, or ``None`` if the tool raised an exception.
    kept_bins: int | None
        The number of bins in the text of a continuous main effect.
    mean_error: float | None
        The root mean square distance between the score in the text and the score in the model, over the training rows,
        as a share of the range of the graph. Only a main effect of a binary classifier or a regressor has it.
    largest_error: float | None
        The largest distance over the bins, as a share of the range.
    error: str
        The start of the text of the exception, or an empty text.

    """

    model: str
    kind: str
    term: str
    bins: int
    tool: str
    tokens: int | None = None
    kept_bins: int | None = None
    mean_error: float | None = None
    largest_error: float | None = None
    error: str = ""


@attrs.frozen
class _CountedBudget:
    """A budget check with the count of a tokenizer, as the check of TalkToEBM, in place of an estimate."""

    estimated_tokens: int
    status: BudgetLevel


def _count_tokens(text: str) -> int:
    return len(tiktoken.encoding_for_model("gpt-4").encode(text))


def _check_counted(*, text: str, max_tokens: int, overbudget_percent: int) -> _CountedBudget:
    tokens = _count_tokens(text)
    limit = max_tokens * (100 + overbudget_percent) / 100
    return _CountedBudget(tokens, BudgetLevel.OVER if tokens > limit else BudgetLevel.OK)


def _write(tool: str, model: Model, term: int) -> str:
    if tool == "talktoebm":
        return t2ebm_graphs.graph_to_text(t2ebm_graphs.extract_graph(model, term), max_tokens=MAX_TOKENS)
    # EBaMl lets its estimate go 50 % over the budget by default, and TalkToEBM counts and stops at the budget
    overbudget = OVERBUDGET_PERCENT if tool == "ebaml" else 0
    check = _check_counted if tool == "ebaml-counted" else check_token_budget
    if len(model.term_features_[term]) > 1:
        return PairGraph.from_ebm(model, model.term_names_[term]).to_text(
            PairTextOptions(max_tokens=MAX_TOKENS, overbudget_percent=overbudget),
            check_budget=check,
        )
    # describe_graph passes the same check, and the default of to_text checks nothing
    return EBMGraph.from_ebm(model, term).to_text(
        max_tokens=MAX_TOKENS,
        overbudget_percent=overbudget,
        check_budget=check,
    )


def _means(text: str) -> Mapping[str, float]:
    # both tools write the scores as one JSON object on the line of the means
    found = re.search(r"^Means: (\{.*\})$", text, re.MULTILINE)
    if found is None:
        msg = "The text has no line with the means."
        raise ValueError(msg)
    return {key: float(value) for key, value in msgspec.json.decode(found[1]).items()}


def _scores_in_text(model: Model, term: int, text: str) -> npt.NDArray[np.float64]:
    """Read the score of each bin of the model from the text.

    Returns
    -------
    npt.NDArray[np.float64]
        One score for each real bin, in the order of the model.

    """
    means = _means(text)
    (feature,) = model.term_features_[term]
    bins = model.bins_[feature][0]
    if model.feature_types_in_[feature] != "continuous":
        return np.array([means[name] for name in sorted(bins, key=bins.__getitem__)])
    starts = np.array([float(key[1:-1].split(",")[0]) for key in means])
    low, _ = model.feature_bounds_[feature]
    edges = np.concatenate([[low], bins])
    # a bin of the text starts at the left edge of a bin of the model
    positions = np.clip(np.searchsorted(starts, edges, side="right") - 1, 0, None)
    return np.fromiter(means.values(), dtype=float)[positions]


def _measure(name: str, kind: str, model: Model, term: int, tool: str) -> TermText:
    label = model.term_names_[term]
    kind = "pair" if len(model.term_features_[term]) > 1 else kind
    scores = model.term_scores_[term]
    bins = int(np.prod([size - 2 for size in model.bin_weights_[term].shape]))
    # t2ebm converts each score to one number, and a multiclass term has one score for each class. So its TypeError
    # there is a limit of the tool, with each version of numpy.
    known = (TypeError,) if (kind, tool) == ("multiclass", "talktoebm") else ()
    written = attempt(lambda: _write(tool, model, term), known_failures=known)
    if written.result is None:
        return TermText(name, kind, label, bins, tool, error=f"{written.error}: {written.detail}"[:160])
    text = written.result
    tokens = _count_tokens(text)
    if kind in {"pair", "multiclass"}:
        return TermText(name, kind, label, bins, tool, tokens)
    real, weights = scores[1:-1], model.bin_weights_[term][1:-1]
    gaps = np.abs(_scores_in_text(model, term, text) - real)
    span = float(real.max() - real.min()) or 1.0
    return TermText(
        name,
        kind,
        label,
        bins,
        tool,
        tokens,
        kept_bins=len(_means(text)),
        mean_error=float(np.sqrt(np.average(gaps**2, weights=weights))) / span,
        largest_error=float(gaps.max()) / span,
    )


def _model(kind: str, name: str) -> Model:
    if kind in {"binary", "pair"}:
        return fitted(name, split(load(name)), pairs=PAIRS if kind == "pair" else 0)
    data = read_task(name)
    order = np.random.default_rng(SEED).permutation(len(data.target))[:FIT_ROWS]
    rows, target = data.rows[order], data.target[order]
    if kind == "regression":
        return ExplainableBoostingRegressor(interactions=0, random_state=SEED, n_jobs=1).fit(rows, target)
    classes = np.array(["bad", "medium", "good"])[np.digitize(target, QUALITY_CUTS)]
    return ExplainableBoostingClassifier(interactions=0, random_state=SEED, n_jobs=1).fit(rows, classes)


def run_job(job: tuple[str, str]) -> list[TermText]:
    """Write every term of one model with both tools.

    Parameters
    ----------
    job: tuple[str, str]
        The kind of the model, and the dataset.

    Returns
    -------
    list[TermText]
        One result for each term and tool.

    """
    warnings.filterwarnings("ignore")
    kind, name = job
    model = _model(kind, name)
    # the main effects of the models with pairs are already in the models without pairs
    terms = [
        position for position, features in enumerate(model.term_features_) if (len(features) > 1) == (kind == "pair")
    ]
    label = "binary" if kind == "pair" else kind
    return [_measure(name, label, model, term, tool) for term, tool in itertools.product(terms, TOOLS)]


@attrs.frozen
class Summary:
    """The texts of one tool for one kind of term.

    Attributes
    ----------
    kind: str
        The kind of the terms.
    tool: str
        The tool.
    terms: int
        The number of terms.
    written: int
        The terms that the tool wrote.
    tokens: Estimate | None
        The tokens of a text.
    most_tokens: int
        The tokens of the longest text.
    over_budget: int
        The texts with more tokens than the budget.
    mean_error: Estimate | None
        The mean of ``TermText.mean_error``.
    largest_error: float | None
        The largest ``TermText.largest_error``.
    errors: list[str]
        One example of each exception.

    """

    kind: str
    tool: str
    terms: int
    written: int
    tokens: Estimate | None
    most_tokens: int
    over_budget: int
    mean_error: Estimate | None
    largest_error: float | None
    errors: list[str]


def summarize(kind: str, tool: str, texts: Sequence[TermText]) -> Summary:
    """Summarize the texts of one tool for one kind of term.

    Parameters
    ----------
    kind: str
        The kind of the terms.
    tool: str
        The tool.
    texts: Sequence[TermText]
        Every text of the suite.

    Returns
    -------
    Summary
        The summary.

    """
    own = [text for text in texts if (text.kind, text.tool) == (kind, tool)]
    tokens = [text.tokens for text in own if text.tokens is not None]
    errors = {text.error.split(":", maxsplit=1)[0]: text.error for text in own if text.error}
    return Summary(
        kind=kind,
        tool=tool,
        terms=len(own),
        written=len(tokens),
        tokens=estimate(tokens),
        most_tokens=max(tokens, default=0),
        over_budget=sum(count > MAX_TOKENS for count in tokens),
        mean_error=estimate([text.mean_error for text in own if text.mean_error is not None]),
        largest_error=max((text.largest_error for text in own if text.largest_error is not None), default=None),
        errors=list(errors.values()),
    )


@attrs.frozen
class Results:
    """The summaries, and each term behind them."""

    summaries: list[Summary]
    terms: list[TermText]


def run(*, workers: int = 4, progress: bool = True) -> None:
    """Run the suite, and write its results.

    Parameters
    ----------
    workers: int
        The number of processes.
    progress: bool
        Whether to show a progress bar.

    """
    run_jobs(
        fit_job,
        [*fit_jobs(MAIN_EFFECT_DATASETS), *fit_jobs(PAIR_DATASETS, pairs=PAIRS)],
        workers=workers,
        progress=progress,
    )
    jobs = [
        *(("binary", name) for name in MAIN_EFFECT_DATASETS),
        *(("pair", name) for name in PAIR_DATASETS),
        *(("regression", name) for name in REGRESSION_TASKS),
        ("multiclass", MULTICLASS_TASK),
    ]
    texts = list(itertools.chain.from_iterable(run_jobs(run_job, jobs, workers=workers, progress=progress)))
    kinds = ("binary", "regression", "pair", "multiclass")
    summaries = [summarize(kind, tool, texts) for kind, tool in itertools.product(kinds, TOOLS)]
    write_results("graph_texts", Results(summaries, texts))
