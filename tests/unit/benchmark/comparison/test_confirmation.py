"""Tests of the planned tests: a run cannot drop a case, and chance alone seldom shows a claim."""

from collections.abc import Sequence

import attrs
import numpy as np
import pytest
from benchmark.comparison.confirmation import IncompleteRunError, Outcome, confirm, holm
from benchmark.comparison.plans import Claim, Hypothesis, Models, Plan, Role, Status


def _claim(name: str, role: Role, claim: Claim = Claim.BETTER, margin: float = 0.2) -> Hypothesis:
    return Hypothesis(name, role, claim, "ours", "theirs", "valid", margin)


def _plan(cases: int, *hypotheses: Hypothesis) -> Plan:
    return Plan(
        status=Status.READY,
        question="Does it help?",
        suite="s",
        methods=["ours", "theirs"],
        groups={"hard": cases},
        hypotheses=list(hypotheses) or [_claim("main", Role.PRIMARY)],
        models=Models(["a/writer"], "a/reader", {"a/writer": "a", "a/reader": "a"}),
        power=0.9,
        spread=0.5,
        spread_source="a pilot",
        exclusions=[],
        most_dollars=1,
    )


def _outcomes(ours: Sequence[float], theirs: Sequence[float]) -> list[Outcome]:
    pairs = [("ours", ours), ("theirs", theirs)]
    return [
        Outcome("hard", str(case), method, {"valid": score})
        for method, scores in pairs
        for case, score in enumerate(scores)
    ]


def test_a_clear_gain_shows_the_claim() -> None:
    (verdict,) = confirm(_plan(20), _outcomes([1] * 20, [0, 1] * 10)).verdicts
    assert verdict.shown
    assert verdict.difference.mean == pytest.approx(0.5)


def test_a_method_that_is_worse_is_never_shown_as_better() -> None:
    (verdict,) = confirm(_plan(20), _outcomes([0] * 20, [1] * 20)).verdicts
    assert (verdict.shown, verdict.p_value) == (False, 1.0)


def test_no_difference_found_is_no_proof_of_equality() -> None:
    equal = _claim("equal", Role.PRIMARY, Claim.EQUIVALENT, margin=0.1)
    (verdict,) = confirm(_plan(12, equal), _outcomes([1] * 12, [1] * 12)).verdicts
    assert not verdict.shown
    (verdict,) = confirm(_plan(40, equal), _outcomes([1] * 40, [1] * 40)).verdicts
    assert verdict.shown


def test_a_difference_as_large_as_the_margin_is_no_equality() -> None:
    equal = _claim("equal", Role.PRIMARY, Claim.EQUIVALENT)
    (verdict,) = confirm(_plan(50, equal), _outcomes([1] * 50, [0] * 10 + [1] * 40)).verdicts
    assert (verdict.shown, verdict.p_value) == (False, 1.0)


def test_a_failure_scores_zero_and_keeps_its_place() -> None:
    outcomes = _outcomes([1] * 20, [1] * 20)
    outcomes[0] = attrs.evolve(outcomes[0], scores={}, failure="NoReplyError")
    found = confirm(_plan(20), outcomes)
    assert found.verdicts[0].difference.mean == pytest.approx(-1 / 20)
    assert (found.counts[0].planned, found.counts[0].answered) == (20, 19)
    assert found.counts[0].failures == {"NoReplyError": 1}


@pytest.mark.parametrize(
    "outcomes",
    [
        _outcomes([1] * 19, [0] * 19),
        _outcomes([1] * 20, [0] * 20)[1:],
        [*_outcomes([1] * 20, [0] * 20), Outcome("hard", "0", "ours", {"valid": 1})],
        [*_outcomes([1] * 20, [0] * 20), Outcome("hard", "0", "another", {"valid": 1})],
        _outcomes([2] * 20, [0] * 20),
        [attrs.evolve(outcome, scores={"nicer": 1}) for outcome in _outcomes([1] * 20, [0] * 20)],
    ],
    ids=["too few cases", "a dropped answer", "a second try", "an unplanned method", "no share", "another score"],
)
def test_a_run_that_differs_from_its_plan_gives_no_result(outcomes: list[Outcome]) -> None:
    with pytest.raises(IncompleteRunError):
        confirm(_plan(20), outcomes)


def test_the_primary_claim_pays_nothing_for_the_secondary_ones() -> None:
    claims = [_claim("a", Role.SECONDARY), _claim("main", Role.PRIMARY), _claim("b", Role.SECONDARY)]
    found = confirm(_plan(20, *claims), _outcomes([1] * 20, [0] * 6 + [1] * 14)).verdicts
    p_value = found[0].p_value
    assert [verdict.adjusted_p_value for verdict in found] == pytest.approx([2 * p_value, p_value, 2 * p_value])


def test_holm_corrects_as_in_a_known_example() -> None:
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_chance_shows_a_claim_in_about_one_run_of_twenty_at_most() -> None:
    generator = np.random.default_rng(0)
    hypotheses = [_claim("main", Role.PRIMARY), *(_claim(str(name), Role.SECONDARY) for name in range(3))]
    shown = 0
    for _ in range(100):
        ours, theirs = generator.integers(0, 2, (2, 30)).tolist()
        shown += confirm(_plan(30, *hypotheses), _outcomes(ours, theirs)).verdicts[0].shown
    # the test has two sides and only a gain counts, so the expected number is 2.5
    assert shown <= 8
