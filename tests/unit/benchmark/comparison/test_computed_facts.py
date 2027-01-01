"""Tests of the experiment on computed facts. No test sends a request."""

import itertools
from collections.abc import Callable, Mapping, Sequence

import attrs
import msgspec
import pytest
from benchmark.comparison import chat_client, computed_facts, fact_cases
from benchmark.comparison.computed_facts import METHODS, collect, measure_spread
from benchmark.comparison.confirmation import Outcome, check_complete
from benchmark.comparison.evidence import Evidence
from benchmark.comparison.fact_cases import GROUPS, Problem
from benchmark.comparison.plans import PLANS_DIR, Models, Plan, read_plan

import baml_sdk
from ebaml.core.exceptions import LLMReplyError
from ebaml.llm.sdk_steps import SDKValue
from tests.unit.ebaml.conftest import fake_sdk

WRITER: str = "lab/writer:free"
READER: str = "lab/reader:free"
CHANGES: str = msgspec.json.encode({"changes": {"income": 9.0, "debt": 0.0}}).decode()


@pytest.fixture(name="evidence")
def _evidence(monkeypatch: pytest.MonkeyPatch) -> Evidence:
    evidence = Evidence()
    monkeypatch.setattr(chat_client, "_evidence", evidence)
    return evidence


@pytest.fixture(name="plan")
def _plan(problem: Problem, monkeypatch: pytest.MonkeyPatch) -> Plan:
    group = fact_cases.Group(lambda: (problem, problem.training.rows))
    monkeypatch.setattr(fact_cases, "GROUPS", {"several-changes": group})
    plan = attrs.evolve(read_plan(PLANS_DIR / "computed-facts.yml"), methods=[*METHODS], hypotheses=[])
    return attrs.evolve(plan, groups={"several-changes": 3}, models=Models([WRITER], READER, {}))


def _llm(replies: Mapping[str, str]) -> Callable[..., str]:
    def ask(model: str, _messages: Sequence[Mapping[str, str]], **_settings: Sequence[int]) -> str:
        if not replies[model]:
            raise chat_client.OutOfTokensError(model)
        return replies[model]

    return ask


def _texts(unchecked: str, checked: str) -> Callable[..., computed_facts.Texts]:
    def explained(_case: fact_cases.Case, _writer: str, *, graphs: bool) -> computed_facts.Texts:
        del graphs
        return computed_facts.Texts(unchecked, checked)

    return explained


def _fake_ebaml(monkeypatch: pytest.MonkeyPatch, *, stays_cut: bool) -> None:
    """Give a first text that leaves the plan out, so that the check of EBaMl asks for a revision, or no text."""

    def explain(**_arguments: SDKValue) -> SDKValue:
        if stays_cut:
            msg = "cut off"
            raise LLMReplyError(msg)
        usage = baml_sdk.TokenUsage(input_tokens=7, output_tokens=2, truncated_attempts=0, samples=[])
        return baml_sdk.LocalExplanationText(
            counterfactual="first",
            sufficient_reason="",
            completions="",
            usage=usage,
        )

    def revise(**_arguments: SDKValue) -> SDKValue:
        usage = baml_sdk.TokenUsage(input_tokens=1, output_tokens=1, truncated_attempts=0, samples=[])
        return baml_sdk.Counted(text="second", usage=usage)

    monkeypatch.setattr(baml_sdk, "explain_local_sync", fake_sdk("explain_local_sync", explain))
    monkeypatch.setattr(baml_sdk, "revise_local_sync", fake_sdk("revise_local_sync", revise))


def test_the_plan_asks_for_what_the_suite_has() -> None:
    plan = read_plan(PLANS_DIR / "computed-facts.yml")
    assert set(plan.methods) <= set(METHODS)
    assert set(plan.groups) == set(GROUPS)


@pytest.mark.usefixtures("evidence")
def test_each_method_gives_one_outcome_for_each_case(plan: Plan, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(computed_facts, "ask", _llm({WRITER: "a text", READER: CHANGES}))
    monkeypatch.setattr(computed_facts, "_explained", _texts("one", "two"))
    outcomes = collect(plan, (), workers=2, progress=False)
    check_complete(plan, outcomes)
    assert {outcome.scores["valid"] for outcome in outcomes} == {1.0}


def test_each_case_that_the_llm_sees_is_noted(
    plan: Plan,
    evidence: Evidence,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(computed_facts, "ask", _llm({WRITER: "a text", READER: CHANGES}))
    outcomes = collect(attrs.evolve(plan, methods=["graphs-only"]), (), workers=2, progress=False)
    assert evidence.cases == {outcome.case for outcome in outcomes}


@pytest.mark.usefixtures("evidence")
def test_a_writer_that_does_not_finish_fails(plan: Plan, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(computed_facts, "ask", _llm({WRITER: "", READER: CHANGES}))
    monkeypatch.setattr(computed_facts, "_explained", _texts("one", ""))
    outcomes = collect(plan, (), workers=2, progress=False)
    assert {outcome.method: outcome.failure for outcome in outcomes} == {
        "graphs-only": "out of tokens",
        "facts-only": "no finished text",
        "graphs-and-facts": "no finished text",
        "facts-only-unchecked": "",
    }


@pytest.mark.usefixtures("evidence")
def test_two_writers_of_one_case_count_as_one_case(plan: Plan, monkeypatch: pytest.MonkeyPatch) -> None:
    other = "lab/other:free"
    plan = attrs.evolve(plan, methods=["graphs-only"], models=Models([WRITER, other], READER, {}))
    monkeypatch.setattr(computed_facts, "ask", _llm({WRITER: "a text", other: "", READER: CHANGES}))
    outcomes = collect(plan, (), workers=2, progress=False)
    assert [outcome.scores["valid"] for outcome in outcomes] == [0.5] * 3
    assert outcomes[0].scores[f"valid of {other}"] == 0


@pytest.fixture(name="read")
def _read(plan: Plan, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Collect the texts that reach the reader.

    Returns
    -------
    list[str]
        The texts, which the test fills.

    """
    texts: list[str] = []

    def read_answer(_case: fact_cases.Case, text: str, _reader: str) -> str:
        texts.append(text)
        return "{}"

    def make_now(_name: str, make: Callable[[], str], **_settings: str) -> str:
        return make()

    assert plan.groups
    monkeypatch.setattr(computed_facts, "cached_text", make_now)
    monkeypatch.setattr(computed_facts, "read_answer", read_answer)
    return texts


def _facts_only(plan: Plan) -> Plan:
    return attrs.evolve(plan, groups={"several-changes": 1}, methods=["facts-only", "facts-only-unchecked"])


def test_the_text_before_the_check_of_ebaml_is_kept(
    plan: Plan,
    read: list[str],
    evidence: Evidence,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_ebaml(monkeypatch, stays_cut=False)
    collect(_facts_only(plan), (), workers=1, progress=False)
    checked, unchecked = read
    assert unchecked == "first"
    assert checked.startswith("second")
    assert evidence.tokens[f"{WRITER} input"] >= 7


@pytest.mark.usefixtures("evidence")
def test_an_explanation_that_stays_cut_off_fails_and_does_not_stop_the_run(
    plan: Plan,
    read: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_ebaml(monkeypatch, stays_cut=True)
    outcomes = collect(_facts_only(plan), (), workers=1, progress=False)
    assert [outcome.failure for outcome in outcomes] == ["no finished text"] * 2
    assert not read


def test_the_spread_for_the_plan_allows_for_a_small_rehearsal() -> None:
    outcomes = [
        Outcome("group", str(case), method, {"valid": float(method == "ours" or case % 2)})
        for case, method in itertools.product(range(10), ("ours", "theirs"))
    ]
    spread = measure_spread(outcomes, "ours", "theirs")
    assert spread.spread == pytest.approx(0.527, abs=0.001)
    assert spread.spread_for_plan > spread.spread
