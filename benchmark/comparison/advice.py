"""The comparison of recourse in words: an LLM that reads the graphs alone, against EBaMl with computed facts.

TalkToEBM asks an LLM to reason about the graphs. This suite gives an LLM every graph of a model and one rejected
person, and asks for the decision and for the smallest change that flips it. EBaMl computes the same facts in Python
and asks the same LLM only for the words. A second LLM reads the changes back from those words, and the model checks
them, so the score of EBaMl includes each number that the words lose or distort.
"""

import itertools
import math
import warnings
from collections.abc import Callable, Mapping, Sequence

import attrs
import msgspec
import numpy as np

from benchmark.comparison.chat_client import (
    READER,
    WRITER,
    OutOfTokensError,
    ask,
    cached_text,
    run_replies,
    show_case,
)
from benchmark.comparison.datasets import load
from benchmark.comparison.estimates import Estimate, estimate, share
from benchmark.comparison.jobs import run_threads, write_results
from benchmark.comparison.models import fitted
from benchmark.comparison.provenance import SOURCES
from benchmark.comparison.replies import Row, apply_changes, blind, read_json
from benchmark.comparison.tables import Split, split
from ebaml import (
    EBMGraph,
    ExplainInstanceRequest,
    LocalOptions,
    ModelOptions,
    check_token_budget,
    compute_local_facts,
    explain_instance,
)
from ebaml.core.ebm_classes import ExplainableBoostingClassifier

# One change flips almost everybody in the first two groups. The third group is harder: its people need two or more.
GROUPS: Mapping[str, int] = {"diabetes": 1, "german": 1, "heloc": 2}
PEOPLE = 12
# the facts of EBaMl with no LLM show whether the computation or the words lose a plan
METHODS = ("llm-alone", "ebaml", "ebaml-facts")
# the smallest change of the model itself, with no confidence margin, because the LLM alone is asked for the same
OPTIONS = LocalOptions(confidence_level=0.0, min_support=0.0, max_steps=3)


@attrs.frozen
class Advice:
    """What one method told one person, checked against the model.

    Attributes
    ----------
    dataset: str
        The dataset.
    person: int
        The position of the person among the rejected test rows of the group.
    method: str
        The method.
    decision_right: bool
        Whether the method gives the class of the model.
    flips: bool
        Whether the model accepts the person after the changes.
    changes: int
        The number of changes.
    fewest: int
        The smallest number of changes that flips the decision, which EBaMl computes.
    unreadable: bool
        Whether a change names no feature of the model or a value that the feature cannot have.
    out_of_tokens: bool
        Whether the LLM reached the token limit before it finished its reply.

    """

    dataset: str
    person: int
    method: str
    decision_right: bool
    flips: bool
    changes: int
    fewest: int
    unreadable: bool
    out_of_tokens: bool


def _values(names: Sequence[str], person: Row) -> str:
    return "\n".join(f"{name}: {value}" for name, value in zip(names, person, strict=True))


_CHANGE_FORMAT = (
    '"changes": an object with the name of each changed feature, copied exactly, and its new value: one number for a'
    " continuous feature, and one category for a categorical feature. If the text gives a range, take a number inside"
    " the range"
)


def _alone(model: ExplainableBoostingClassifier, names: Sequence[str], person: Row) -> str:
    graphs = "\n\n".join(
        EBMGraph.from_ebm(model, position).to_text(
            include_description=False,
            confidence_bounds=False,
            check_budget=check_token_budget,
        )
        for position, _ in enumerate(names)
    )
    prompt = (
        "<model>\nThe model adds the intercept and one score for each feature. It predicts class 1 if the sum is above"
        " 0, and class 0 otherwise. Each graph gives the score for each range of values, [low, high), or for each"
        f" category.\n\nIntercept: {float(model.intercept_[0]):.4f}\n\n{graphs}\n</model>\n\n<person>\n"
        f"{_values(names, person)}\n</person>\n\nCompute the class that the model predicts for this person. Then find"
        " the smallest number of features whose change flips the predicted class, and a new value for each of them."
        ' Reply with one JSON object with two keys. "decision": the class now, 0 or 1. '
        f"{_CHANGE_FORMAT}."
    )
    return ask(WRITER, [{"role": "user", "content": prompt}])


def _computed(key: str, model: ExplainableBoostingClassifier, names: Sequence[str], person: Row) -> str:
    def make() -> str:
        request = ExplainInstanceRequest(
            model,
            dict(zip(names, person.tolist(), strict=True)),
            "The model adds one score for each feature and predicts class 1 if the sum is above 0.",
            local=OPTIONS,
            model=ModelOptions.parse(f"openrouter/{WRITER}"),
        )
        return explain_instance(request).counterfactual

    words = cached_text(f"advice-{key}", make, model=WRITER, sources=SOURCES["advice"])
    prompt = (
        f"<text>\n{words}\n</text>\n\n<person>\n{_values(names, person)}\n</person>\n\nThe text explains the decision"
        " of a model about this person: class 0 or class 1. Read the text, and use nothing else. Reply with one JSON"
        ' object with two keys. "decision": the class now, 0 or 1, as the text says. '
        f"{_CHANGE_FORMAT}. Give only the changes that the text says flip the decision together."
    )
    return ask(READER, [{"role": "user", "content": blind(prompt)}])


def _inside(target: str | tuple[float, float]) -> str | float:
    """Pick a value of a bin.

    Returns
    -------
    str | float
        The category, or the lowest value of a bin of numbers. The first bin has no lowest value, so it gives a value
        just below its end.

    """
    if isinstance(target, str):
        return target
    low, high = target
    return float(low) if math.isfinite(low) else float(np.nextafter(high, -np.inf))


def _facts(model: ExplainableBoostingClassifier, names: Sequence[str], person: Row) -> str:
    facts = compute_local_facts(model, dict(zip(names, person, strict=True)), OPTIONS)
    changes = {
        change.feature: _inside(EBMGraph.from_ebm(model, names.index(change.feature)).x_vals[change.to_bin])
        for change in facts.counterfactuals[0].changes
    }
    return msgspec.json.encode({"decision": 0, "changes": changes}).decode()


def _find_person(dataset: str, number: int, data: Split, model: ExplainableBoostingClassifier) -> tuple[Row, int]:
    """Find a rejected person of the group, and the fewest changes that flip the decision.

    Returns
    -------
    tuple[Row, int]
        The person and the number of changes.

    """
    names = data.training.names
    rejected = data.test.rows[model.predict(data.test.rows) == 0]
    facts = (compute_local_facts(model, dict(zip(names, person, strict=True)), OPTIONS) for person in rejected)
    sizes = (len(fact.counterfactuals[0].changes) for fact in facts)
    fitting = (pair for pair in zip(rejected, sizes, strict=True) if pair[1] >= GROUPS[dataset])
    return next(itertools.islice(fitting, number, None))


_REPLIES: Mapping[str, Callable[[str, ExplainableBoostingClassifier, Sequence[str], Row], str]] = {
    "llm-alone": lambda _key, model, names, person: _alone(model, names, person),
    "ebaml": _computed,
    "ebaml-facts": lambda _key, model, names, person: _facts(model, names, person),
}


def _advise(job: tuple[str, int, str]) -> Advice:
    dataset, number, method = job
    data = split(load(dataset))
    model, names = fitted(dataset, data), data.training.names
    person, fewest = _find_person(dataset, number, data, model)
    show_case(dataset, person)
    try:
        reply = _REPLIES[method](f"{dataset}-{number}", model, names, person)
    except OutOfTokensError:
        reply = None
    found = {} if reply is None else read_json(reply)
    changes = found.get("changes")
    # a parsed reply is untyped, so narrow it once here
    named = changes if isinstance(changes, Mapping) else {}
    row = apply_changes(data.training, person, named)
    return Advice(
        dataset=dataset,
        person=number,
        method=method,
        decision_right=str(found.get("decision")) == "0",
        flips=row is not None and bool(model.predict(row.reshape(1, -1))[0] == 1),
        changes=len(named),
        fewest=fewest,
        unreadable=reply is not None and (row is None or not named),
        out_of_tokens=reply is None,
    )


@attrs.frozen
class Summary:
    """The scores of one method on one dataset.

    Attributes
    ----------
    dataset: str
        The dataset.
    method: str
        The method.
    people: int
        The number of people.
    decision_right: Estimate | None
        The share of right classes.
    flips: Estimate | None
        The share of plans that flip the decision of the model.
    smallest: Estimate | None
        The share of plans that flip the decision with the fewest changes.
    changes: Estimate | None
        The number of changes of the plans that flip.
    unreadable: int
        The replies with no usable change.
    out_of_tokens: int
        The replies that the LLM did not finish.

    """

    dataset: str
    method: str
    people: int
    decision_right: Estimate | None
    flips: Estimate | None
    smallest: Estimate | None
    changes: Estimate | None
    unreadable: int
    out_of_tokens: int


def summarize(dataset: str, method: str, advice: Sequence[Advice]) -> Summary:
    """Summarize the advice of one method on one dataset.

    Parameters
    ----------
    dataset: str
        The dataset.
    method: str
        The method.
    advice: Sequence[Advice]
        All the advice.

    Returns
    -------
    Summary
        The scores.

    """
    own = [item for item in advice if (item.dataset, item.method) == (dataset, method)]
    return Summary(
        dataset=dataset,
        method=method,
        people=len(own),
        decision_right=share([item.decision_right for item in own]),
        flips=share([item.flips for item in own]),
        smallest=share([item.flips and item.changes == item.fewest for item in own]),
        changes=estimate([item.changes for item in own if item.flips]),
        unreadable=sum(item.unreadable for item in own),
        out_of_tokens=sum(item.out_of_tokens for item in own),
    )


@attrs.frozen
class Results:
    """The summaries, the models, and each piece of advice."""

    writer: str
    reader: str
    summaries: list[Summary]
    advice: list[Advice]


def run(*, workers: int = 4, progress: bool = True) -> None:
    """Run the suite, and write its results. It needs ``OPENROUTER_API_KEY`` and uses free models only.

    Parameters
    ----------
    workers: int
        The number of threads.
    progress: bool
        Whether to show a progress bar.

    """
    warnings.filterwarnings("ignore")
    jobs = list(itertools.product(GROUPS, range(PEOPLE), METHODS))
    advice = run_threads(_advise, jobs, threads=workers, progress=progress)
    summaries = [summarize(dataset, method, advice) for dataset, method in itertools.product(GROUPS, METHODS)]
    write_results("advice", Results(WRITER, READER, summaries, advice), replies=run_replies())
