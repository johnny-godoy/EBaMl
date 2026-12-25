"""Tests of the check of an explanation against its facts."""

import pytest

from ebaml.local.fact_types import Change
from ebaml.local.text_checks import MissingTarget, leaked_keys, missing_targets, state_targets


def _change(to_value: str, *, feature: str = "income", from_value: str = "30000") -> Change:
    return Change(feature, from_value, to_value, 1.0, 0)


def _states(text: str, change: Change, *, translated: bool = False) -> bool:
    return not missing_targets(text, [[change]], translated=translated)


@pytest.mark.parametrize(
    "written",
    [
        "45,000",
        "45 000",
        "45\u202f000",
        "45'000",
        "45.000",
        "45000",
        "45k",
        "45 K",
        "45 thousand",
        "4.5e+04",
        "4.5e4",
        "45,000.00",
        "45.000,00",
        "just below 50,000",
        # a value inside the bin is a target that the person can reach
        "about 47,500",
    ],
)
def test_a_target_may_be_written_in_the_forms_of_a_number(written: str) -> None:
    assert _states(f"The income would need to rise from 30,000 to {written}.", _change("[4.5e+04, 5e+04)"))


@pytest.mark.parametrize(
    "text",
    [
        # the text of an LLM that nobody could follow
        "The income would have to be raised from 30,000.",
        "The income would have to go from 30000 to a much higher value.",
        "Two inputs change, and class 1 follows.",
        "The income would have to go from 30000 to 60000.",
        "The income would have to go from 30000 to 4500.",
    ],
)
def test_a_text_with_no_target_is_found(text: str) -> None:
    change = _change("[4.5e+04, 5e+04)")
    assert missing_targets(text, [[change]]) == [MissingTarget(1, change)]


@pytest.mark.parametrize(
    ("text", "target", "states"),
    [
        ("move to between -8 and -7.5", "[-8, -7.5)", True),
        ("move to \u22128", "[-8, -7.5)", True),
        ("bewege es auf minus 8", "[-8, -7.5)", True),
        ("move to 8", "[-8, -7.5)", False),
        ("a value of 59\u201361.5", "[59, 61.5)", True),
        ("a value from 60\u201370", "[50, 70)", True),
        ("a rate of 35%", "[0.35, 0.4)", True),
        ("a rate of 35 %", "[0.35, 0.4)", True),
        ("2 million", "[2e+06, 3e+06)", True),
        ("30 or more", "[30, inf)", True),
        # no upper end: another number above 30 says nothing about the target
        ("something above 12, now 48", "[30, inf)", False),
        ("less than 5", "[-inf, 5)", True),
        # an end after rounding, but not so far that it means another value
        ("about 5", "[4.97, 4.99)", True),
        ("about 62", "[61.7, 61.9)", True),
        ("class 0 now", "[0.4, 0.45)", False),
        ("nothing", "[0, 0.5)", False),
        ("down to 0", "[0, 0.5)", True),
        # 1.500 is 1500 in German and 1.5 in English
        ("auf 1.500", "[1500, 1600)", True),
        ("to 1.500", "[1.5, 1.6)", True),
        ("1,234,567", "[1.23e+06, 1.24e+06)", True),
        ("1.234.567,8", "[1.23e+06, 1.24e+06)", True),
        # a version or a date is no number with groups
        ("on 1.2.34", "[12, 13)", False),
    ],
)
def test_the_check_reads_signs_ranges_units_and_rounded_ends(text: str, target: str, *, states: bool) -> None:
    assert _states(text, _change(target, from_value="7")) is states


def test_the_value_of_now_does_not_pass_for_a_target_that_holds_it() -> None:
    # the plan of another input can start inside the bin of the first one
    income = _change("[40, 60)", from_value="10")
    age = _change("[20, 30)", feature="age", from_value="50")
    text = "The income would rise from 10, and the age would go from 50 to 20."
    assert missing_targets(text, [[income, age]]) == [MissingTarget(1, income)]
    # an end of the bin counts, even when another input starts there
    assert missing_targets(text.replace("from 10,", "from 10 to 40 (now 40),"), [[income, age]]) == []


@pytest.mark.parametrize("name", ["Inq45days", "score 45"])
def test_a_number_in_the_name_of_an_input_is_no_target(name: str) -> None:
    change = _change("[45, 50)", feature=name)
    assert not _states(f"Lower {name.upper()} from 30000.", change)
    assert _states(f"Lower {name} to 45.", change)


def test_a_category_is_compared_as_words() -> None:
    owner = _change("own_house", feature="housing", from_value="rent")
    assert _states("Move the housing from rent to Own house.", owner)
    assert not _states("Move the housing away from rent.", owner)
    assert not _states("Move the housing from rent to disown houses.", owner)
    # the name of the input is no statement of its value
    assert not _states("Change the house.", _change("house", feature="house", from_value="flat"))


def test_a_translated_text_may_translate_a_category_with_no_digit() -> None:
    assert _states("Pasa a casa propia.", _change("own house"), translated=True)
    assert not _states("Cambia la cuenta.", _change("A14"), translated=True)
    assert _states("Cambia la cuenta a A14.", _change("A14"), translated=True)


def test_each_plan_must_state_its_targets() -> None:
    first, second = _change("[45, 50)"), _change("[70, 80)")
    assert missing_targets("Raise it to 45, or by much more.", [[first], [second]]) == [MissingTarget(2, second)]
    assert missing_targets("Nothing to change.", []) == []


def test_a_key_of_the_facts_in_a_text_is_found_unless_it_names_an_input() -> None:
    facts = '{"is_optimal": true, "changes": [{"is_optimal": true, "number_of_changes": 2}], "max_debt": 1}'
    text = 'As is_optimal is true, the changes are the fewest ("number_of_changes" is 2), and max_debt stays.'
    assert leaked_keys(text, facts, ["max_debt"]) == ["is_optimal", "number_of_changes"]
    assert leaked_keys("The set is optimal, and the changes are few.", facts, []) == []


def test_the_added_text_gives_each_target_in_words() -> None:
    changes = [_change("[45, 50)"), _change("[30, inf)", feature="age", from_value="20"), _change("[-inf, 5)")]
    missing = [MissingTarget(1, change) for change in changes]
    assert state_targets(missing, plan_count=1) == (
        "The exact values that this text leaves out: income from 30000 to a value from 45 to just below 50;"
        " age from 20 to 30 or more; income from 30000 to a value below 5."
    )
    category = MissingTarget(2, _change("A14", feature="account", from_value="A11"))
    assert state_targets([category], plan_count=2) == (
        "The exact values that this text leaves out: account from A11 to A14 in plan 2."
    )


def test_the_text_added_to_a_translation_has_no_english_words() -> None:
    missing = [MissingTarget(1, _change("[45, 50)")), MissingTarget(2, _change("A14", feature="account"))]
    assert state_targets(missing, plan_count=2, translated=True) == (
        "(1) income: 30000 \u2192 [45, 50)\n(2) account: 30000 \u2192 A14"
    )
    assert state_targets(missing[:1], plan_count=1, translated=True) == "income: 30000 \u2192 [45, 50)"
