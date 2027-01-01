"""The experiment on computed facts, which asks when an LLM needs them to explain an EBM.

Each method writes a text for a person, and one reader turns every text into the same JSON object. So an error of the
reader costs each method alike, and the model checks the object. The methods differ in what the writer gets:

- ``graphs-only``: every graph of the model. The LLM does the reasoning.
- ``facts-only``: the facts that EBaMl computes. This is ``explain_instance`` as users call it.
- ``graphs-and-facts``: both.
- ``facts-only-unchecked``: the first text of ``facts-only``, without the check that EBaMl makes of its text.

``collect`` runs a plan on held-out cases. ``run`` is the rehearsal on development cases with free models: it shows
that the suite works, and it measures the spread that the sample size of the plan needs.
"""

import functools
import itertools
from collections.abc import Callable, Collection, Generator, Mapping, Sequence

import attrs
import msgspec
import numpy as np
from scipy import stats

from benchmark.comparison.cases import Part
from benchmark.comparison.chat_client import (
    READER,
    WRITER,
    OutOfTokensError,
    ask,
    cached_text,
    count_tokens,
    run_replies,
    show_case,
)
from benchmark.comparison.confirmation import Outcome
from benchmark.comparison.estimates import Estimate, paired_difference, share
from benchmark.comparison.fact_cases import GROUPS, Case, all_cases
from benchmark.comparison.jobs import run_threads, write_results
from benchmark.comparison.plans import Models, Plan
from benchmark.comparison.provenance import SOURCES
from benchmark.comparison.replies import blind, read_json
from ebaml import ExplainInstanceRequest, LLMReplyError, ModelOptions
from ebaml.llm.drivers import SDK_TYPES, run_sync
from ebaml.llm.pipelines import explain_instance_pipeline
from ebaml.llm.sdk_steps import SDKCall, SDKValue, Step

METHODS = ("graphs-only", "facts-only", "graphs-and-facts", "facts-only-unchecked")
# A writer that reasons over a whole model needs many tokens, so each method gets this limit. In the rehearsal, 32,000
# tokens were too few for 4 of 60 cases of the LLM alone, and a low limit must not decide the comparison.
WRITER_TOKENS = 128_000
REHEARSAL = "computed_facts_rehearsal"
REHEARSED_CASES = 10
SENTENCES = 5
# the chance that the real spread is below the one that the rehearsal reports for the plan
SPREAD_CONFIDENCE = 0.8


@attrs.frozen
class Texts:
    """The text of EBaMl before and after its own check. Both are empty if the LLM did not finish."""

    unchecked: str
    checked: str


def _person(case: Case) -> str:
    return "\n".join(f"{name}: {value}" for name, value in case.problem.instance(case.row).items())


def _task(case: Case) -> str:
    if case.asks_for_reason:
        return (
            "Find the class that the model predicts for this person. Then find the smallest set of features that"
            " settles this class: as long as these features keep their values, the class stays the same, whatever"
            " values all the other features take."
        )
    wanted = "another class" if case.problem.goal is None else f"the class {case.problem.goal}"
    locked = f" The person cannot change these features: {', '.join(case.locked)}." if case.locked else ""
    return (
        "Find the class that the model predicts for this person. Then find the smallest number of features whose"
        f" change makes the model predict {wanted}, and the values that they must reach.{locked}"
    )


def _graphs_only(case: Case, writer: str) -> str:
    detail = (
        "each feature of the set" if case.asks_for_reason else "each feature to change and the values it must reach"
    )
    prompt = (
        f"<model>\n{case.problem.text}\n</model>\n\n<person>\n{_person(case)}\n</person>\n\n<task>\n{_task(case)}\n"
        f"</task>\n\nExplain the answer to a person who knows nothing about machine learning, in at most {SENTENCES}"
        f" sentences of plain prose. Name {detail}, and copy the name of each feature exactly."
    )
    return ask(writer, [{"role": "user", "content": prompt}], token_limits=[WRITER_TOKENS])


@attrs.define
class _Watch:
    """Follows the requests of ``explain_instance``: the first text before any check, and the tokens."""

    writer: str
    first: SDKValue = None

    def see(self, step: Step, reply: SDKValue) -> None:
        if not isinstance(step, SDKCall):
            return
        if step.name == "explain_local":
            self.first = reply
        usage = getattr(reply, "usage", None)
        if usage is not None:
            count_tokens(self.writer, usage.input_tokens, usage.output_tokens)

    def follow[R](self, pipeline: Generator[Step, SDKValue, R]) -> Generator[Step, SDKValue, R]:
        """Run a pipeline unchanged, and see each reply.

        Returns
        -------
        R
            The result of the pipeline.

        Yields
        ------
        Step
            The steps of the pipeline.

        """
        resume: Callable[[], Step] = functools.partial(next, pipeline)
        while True:
            try:
                step = resume()
            except StopIteration as finished:
                return finished.value  # ruff: ignore[return-in-generator] -- a pipeline is a generator with a result
            try:
                reply = yield step
            except Exception as error:  # ruff: ignore[catch-exception-or-base-exception] -- the pipeline itself decides about each error
                resume = functools.partial(pipeline.throw, error)
            else:
                self.see(step, reply)
                resume = functools.partial(pipeline.send, reply)


def _explained(case: Case, writer: str, *, graphs: bool) -> Texts:
    """Let EBaMl explain a case.

    Returns
    -------
    Texts
        Its text before and after the check.

    """

    def make() -> str:
        request = ExplainInstanceRequest(
            case.problem.model,
            case.problem.instance(case.row),
            case.problem.text if graphs else case.problem.text.partition("\n\n")[0],
            num_sentences=SENTENCES,
            local=case.problem.options(case.locked),
            # the same settings as the requests of the other methods
            model=ModelOptions("openrouter", writer, temperature=0.0, max_output_tokens=WRITER_TOKENS),
        )
        watch = _Watch(writer)
        field = "sufficient_reason" if case.asks_for_reason else "counterfactual"
        try:
            done = run_sync(watch.follow(explain_instance_pipeline(request, SDK_TYPES)))
        except LLMReplyError:
            # the LLM did not finish after the retries of EBaMl, and this is a failure of the method
            return msgspec.json.encode(Texts("" if watch.first is None else getattr(watch.first, field), "")).decode()
        return msgspec.json.encode(Texts(getattr(watch.first, field), getattr(done, field))).decode()

    name = f"{'both' if graphs else 'facts'}-{case.group}-{case.key}-{writer.replace('/', '-')}"
    return msgspec.json.decode(cached_text(name, make, model=writer, sources=SOURCES["computed_facts"]), type=Texts)


_WRITE: Mapping[str, Callable[[Case, str], str]] = {
    "graphs-only": _graphs_only,
    "facts-only": lambda case, writer: _explained(case, writer, graphs=False).checked,
    "graphs-and-facts": lambda case, writer: _explained(case, writer, graphs=True).checked,
    "facts-only-unchecked": lambda case, writer: _explained(case, writer, graphs=False).unchecked,
}


def read_answer(case: Case, text: str, reader: str) -> str:
    """Let the reader turn a text into a JSON object.

    Parameters
    ----------
    case: Case
        The case.
    text: str
        The text of a method.
    reader: str
        The model that reads.

    Returns
    -------
    str
        The reply of the reader.

    """
    wanted = (
        '"features": a list with the name of each feature that, as the text says, settles the prediction together with'
        " the others. Copy each name exactly from the list of the person. Leave out a feature that the text only"
        " mentions"
        if case.asks_for_reason
        else '"changes": an object with each feature that the text says to change, and its new value: one number for a'
        " number, and one category for a category. Copy each name exactly from the list of the person. If the text"
        " gives a range or a limit, take a number that fits it. Give only the changes that the text says work together"
    )
    prompt = (
        f"<text>\n{text}\n</text>\n\n<person>\n{_person(case)}\n</person>\n\nThe text explains the prediction of a"
        " model about this person. Read the text, and use nothing else: do not correct it or complete it. Reply with"
        f" one JSON object with one key. {wanted}."
    )
    return ask(reader, [{"role": "user", "content": blind(prompt)}])


@attrs.frozen
class _Job:
    """One method of one case, with one writer."""

    case: Case
    method: str
    writer: str
    reader: str


@attrs.frozen
class _Answer:
    """The scores of a job, or why it has none."""

    scores: dict[str, float]
    failure: str = ""


def _answer(job: _Job) -> _Answer:
    show_case(job.case.problem.dataset, job.case.row)
    try:
        text = _WRITE[job.method](job.case, job.writer)
        if not text.strip():
            return _Answer({}, "no finished text")
        return _Answer(job.case.judge(read_json(read_answer(job.case, text, job.reader))))
    except OutOfTokensError:
        return _Answer({}, "out of tokens")


def _outcome(case: Case, method: str, writers: Sequence[str], answers: Sequence[_Answer]) -> Outcome:
    """Average the writers of one case, because the cases must be independent and the writers of a case are not.

    Returns
    -------
    Outcome
        The outcome of the method.

    """
    failures = [answer.failure for answer in answers if answer.failure]
    if len(failures) == len(answers):
        return Outcome(case.group, case.key, method, {}, failures[0])
    names = dict.fromkeys(itertools.chain.from_iterable(answer.scores for answer in answers))
    scores = {name: sum(answer.scores.get(name, 0.0) for answer in answers) / len(answers) for name in names}
    if len(writers) > 1:
        scores |= {
            f"valid of {writer}": answer.scores.get("valid", 0.0)
            for writer, answer in zip(writers, answers, strict=True)
        }
    return Outcome(case.group, case.key, method, scores)


def _outcomes(
    cases: Sequence[Case],
    methods: Sequence[str],
    models: Models,
    *,
    workers: int,
    progress: bool,
) -> list[Outcome]:
    def both_texts(job: _Job) -> list[_Answer]:
        # the two methods with the facts alone share their requests, so one thread runs them in order
        return [_answer(attrs.evolve(job, method=method)) for method in job.method.split("+")]

    shared = "+".join(method for method in methods if method.startswith("facts-only"))
    lanes = [shared, *(method for method in methods if not method.startswith("facts-only"))]
    jobs = [
        _Job(case, lane, writer, models.reader)
        for case, lane, writer in itertools.product(cases, filter(None, lanes), models.writers)
    ]
    found = run_threads(both_texts, jobs, threads=workers, progress=progress)
    answers = {
        (job.case.group, job.case.key, method, job.writer): answer
        for job, lane in zip(jobs, found, strict=True)
        for method, answer in zip(job.method.split("+"), lane, strict=True)
    }
    return [
        _outcome(case, method, models.writers, [answers[case.group, case.key, method, name] for name in models.writers])
        for case, method in itertools.product(cases, methods)
    ]


def collect(plan: Plan, seen: Collection[str], *, workers: int, progress: bool) -> list[Outcome]:
    """Run each method of a plan on held-out cases.

    Parameters
    ----------
    plan: Plan
        The plan.
    seen: Collection[str]
        The names of the cases that an LLM answered about before this run.
    workers: int
        The number of threads.
    progress: bool
        Whether to show a progress bar.

    Returns
    -------
    list[Outcome]
        One outcome for each case and method.

    """
    cases = all_cases(plan.groups, part=Part.HELD_OUT, seen=seen)
    return _outcomes(cases, plan.methods, plan.models, workers=workers, progress=progress)


@attrs.frozen
class Summary:
    """The valid answers of one method in one group of the rehearsal."""

    group: str
    method: str
    valid: Estimate | None
    failures: int


@attrs.frozen
class Spread:
    """How much two methods differ from case to case, which decides the sample size of the plan.

    Attributes
    ----------
    first, second: str
        The methods.
    difference: Estimate | None
        The mean of the paired differences. It is exploratory and supports no claim.
    spread: float
        The standard deviation of the paired differences.
    spread_for_plan: float
        A limit that the real standard deviation stays below with the chance ``SPREAD_CONFIDENCE``. A small rehearsal
        can find a spread that is too small, and the plan would then have too few cases.

    """

    first: str
    second: str
    difference: Estimate | None
    spread: float
    spread_for_plan: float


@attrs.frozen
class Rehearsal:
    """The result of the rehearsal."""

    writer: str
    reader: str
    summaries: list[Summary]
    spreads: list[Spread]
    outcomes: list[Outcome]


def measure_spread(outcomes: Sequence[Outcome], first: str, second: str) -> Spread:
    """Measure how much two methods differ from case to case.

    Parameters
    ----------
    outcomes: Sequence[Outcome]
        The outcomes of the same cases for each method.
    first, second: str
        The methods.

    Returns
    -------
    Spread
        The spread.

    """
    ours, theirs = (
        [item.scores.get("valid", 0.0) for item in outcomes if item.method == name] for name in (first, second)
    )
    spread = float(np.std(np.subtract(ours, theirs), ddof=1))
    freedom = len(ours) - 1
    limit = spread * float(np.sqrt(freedom / stats.chi2.ppf(1 - SPREAD_CONFIDENCE, freedom)))
    return Spread(first, second, paired_difference(ours, theirs), spread, limit)


def run(*, workers: int = 4, progress: bool = True) -> None:
    """Rehearse the experiment on development cases with free models, and write the result.

    Parameters
    ----------
    workers: int
        The number of threads.
    progress: bool
        Whether to show a progress bar.

    """
    # no list of seen cases, so that a later run never changes which cases the rehearsal has
    cases = all_cases(dict.fromkeys(GROUPS, REHEARSED_CASES), part=Part.DEVELOPMENT, seen=())
    outcomes = _outcomes(cases, METHODS, Models([WRITER], READER, {}), workers=workers, progress=progress)
    summaries = []
    for group, method in itertools.product(GROUPS, METHODS):
        own = [item for item in outcomes if (item.group, item.method) == (group, method)]
        valid = share([item.scores.get("valid", 0.0) == 1 for item in own])
        summaries.append(Summary(group, method, valid, sum(bool(item.failure) for item in own)))
    spreads = [
        measure_spread(outcomes, first, second)
        for first, second in (("facts-only", "graphs-only"), ("graphs-and-facts", "facts-only"))
    ]
    write_results(REHEARSAL, Rehearsal(WRITER, READER, summaries, spreads, outcomes), replies=run_replies())
