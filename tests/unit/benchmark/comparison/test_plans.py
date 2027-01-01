"""Tests of the plan of an experiment: a plan with an open choice cannot run."""

from pathlib import Path

import attrs
import pytest
from benchmark.comparison.plans import (
    PLANS_DIR,
    Claim,
    Hypothesis,
    Models,
    Plan,
    PlanError,
    Role,
    Status,
    needed_cases,
    plan_problems,
    read_plan,
)

MAIN = Hypothesis("main", Role.PRIMARY, Claim.BETTER, "ours", "theirs", "valid", 0.1)
PLAN = Plan(
    status=Status.READY,
    question="Does it help?",
    suite="s",
    methods=["ours", "theirs"],
    groups={"easy": 60, "hard": 60},
    hypotheses=[MAIN],
    models=Models(["lab/writer"], "lab/reader", {"lab/writer": "lab", "lab/reader": "lab"}),
    power=0.9,
    spread=0.3,
    spread_source="a rehearsal",
    exclusions=[],
    most_dollars=5,
)


def test_a_complete_plan_can_run() -> None:
    assert not plan_problems(PLAN, ["s"])


@pytest.mark.parametrize(
    ("changed", "problem"),
    [
        (attrs.evolve(PLAN, hypotheses=[]), "exactly one hypothesis must be primary, not 0"),
        (attrs.evolve(PLAN, hypotheses=[MAIN, attrs.evolve(MAIN, name="b")]), "must be primary, not 2"),
        (attrs.evolve(PLAN, hypotheses=[MAIN, attrs.evolve(MAIN, role=Role.SECONDARY)]), "the same name"),
        (attrs.evolve(PLAN, hypotheses=[attrs.evolve(MAIN, groups=["hard"])]), "it has 60 cases and needs 95"),
        (attrs.evolve(PLAN, hypotheses=[attrs.evolve(MAIN, groups=["rare"])]), "'rare' is no group"),
        (attrs.evolve(PLAN, hypotheses=[attrs.evolve(MAIN, second="third")]), "'third' is no method"),
        (attrs.evolve(PLAN, hypotheses=[attrs.evolve(MAIN, smallest_effect=0)]), "between 0 and 1"),
        (attrs.evolve(PLAN, power=0.5), "the power is below 0.8"),
        (attrs.evolve(PLAN, spread=0), "the spread above 0"),
        (attrs.evolve(PLAN, spread_source=" "), "the spread needs its source"),
        (attrs.evolve(PLAN, most_dollars=0), "a credit limit"),
        (attrs.evolve(PLAN, suite="t"), "no suite 't'"),
        (attrs.evolve(PLAN, models=Models(["lab/a"], "lab/a", {})), "the reader must differ"),
        (attrs.evolve(PLAN, models=Models([], "lab/a", {})), "at least one writer"),
        (attrs.evolve(PLAN, models=Models(["lab/a"], "lab/b", {"lab/a": "lab"})), "one provider for each model"),
        (attrs.evolve(PLAN, models=Models(["openrouter/free"], "lab/b", {})), "not a router"),
    ],
)
def test_a_plan_with_an_open_choice_cannot_run(changed: Plan, problem: str) -> None:
    assert problem in "; ".join(plan_problems(changed, ["s"]))


def test_the_number_of_cases_follows_the_formula() -> None:
    # ((1.959964 + 1.281552) * 0.3 / 0.1) ** 2 = 94.6, and (1.959964 + 1.644854) for the two sides of an equivalence
    assert needed_cases(Claim.BETTER, 0.1, 0.3, 0.9) == 95
    assert needed_cases(Claim.EQUIVALENT, 0.1, 0.3, 0.9) == 117


def test_an_equivalence_needs_cases_also_with_no_spread() -> None:
    assert needed_cases(Claim.EQUIVALENT, 0.1, 0.001, 0.9) == 36


@pytest.mark.parametrize("path", sorted(PLANS_DIR.glob("*.yml")), ids=lambda path: path.stem)
def test_each_plan_of_the_repository_can_be_read(path: Path) -> None:
    assert read_plan(path).question


@pytest.mark.parametrize("change", [("power", "strength"), ("primary", "main"), ("power: 0.9", "power: high")])
def test_a_misspelled_field_or_value_is_an_error(tmp_path: Path, change: tuple[str, str]) -> None:
    path = tmp_path / "plan.yml"
    path.write_text((PLANS_DIR / "computed-facts.yml").read_text().replace(*change))
    with pytest.raises(PlanError, match=r"plan\.yml"):
        read_plan(path)
