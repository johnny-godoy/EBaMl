"""Check the words of a local explanation against its facts.

A person can act on a counterfactual only if its text says how far each input must go, and an LLM sometimes writes
"a lower value" in place of the target. This module finds the changes whose target a text leaves out, and the keys of
the facts that a text shows to the reader. It reads the text without an LLM.

The check of a target is lenient, because a text can write a number in many forms (``45,000``, ``45 000``, ``45.000``,
``45k``) and can round it. So it can miss an omission when another number of the text falls in the target bin.
"""

import itertools
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence

import attrs

from ebaml.local.fact_types import Change

# a sign, digits with separators, an exponent, and a word or a letter that multiplies the number
_NUMBER: re.Pattern[str] = re.compile(
    r"(?P<sign>(?:[-\u2212\u2013\u2014]|\b(?:minus|menos|moins))\s?)?"
    r"(?<![\w.])(?P<digits>\d{1,3}(?:[ \u00a0\u202f'\u2019]\d{3})+(?:[.,]\d+)?(?!\d)|\d+(?:[.,]\d+)*)"
    r"(?P<exponent>e[-+]?\d+)?(?:\s?(?P<unit>[a-z]+|%))?",
    re.IGNORECASE,
)
_UNITS: Mapping[str, float] = {
    **dict.fromkeys(("k", "thousand", "tausend", "mil", "mille"), 1e3),
    **dict.fromkeys(("m", "million", "millionen", "millones", "millions"), 1e6),
    "%": 1e-2,
}
_GROUP_SIZE = 3
_INTERVAL: re.Pattern[str] = re.compile(r"\[(?P<low>[^,\[\]]+), (?P<high>[^,\[\]]+)\)")
# a rounded end of a bin may differ from the end by this share of it, so that "0" does not pass for 0.4
_ROUNDING = 0.05
_KEY: re.Pattern[str] = re.compile(r'"([a-z]+(?:_[a-z]+)+)":')


@attrs.frozen
class _Number:
    """One reading of a number of a text, and the half of the unit of its last digit."""

    value: float
    half_unit: float

    def names(self, end: float) -> bool:
        """Tell whether the number is an end of a bin, or the end after rounding.

        Returns
        -------
        bool
            Whether it is.

        """
        gap = abs(self.value - end)
        return math.isfinite(end) and gap <= min(self.half_unit, _ROUNDING * abs(end)) + 1e-9 * abs(end)


@attrs.frozen
class MissingTarget:
    """A change of a plan whose target a text leaves out.

    Attributes
    ----------
    plan_number: int
        The position of the plan, from 1.
    change: Change
        The change.

    """

    plan_number: int
    change: Change


def _without_names(text: str, names: Iterable[str]) -> str:
    # a name can hold a number, such as "Inq7days", and a category
    for name in sorted(names, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", text, flags=re.IGNORECASE)
    return text


def _readings(digits: str) -> Iterator[_Number]:
    """Read digits with separators in each way that a language allows: ``1.500`` is 1500 in German and 1.5 in English.

    Yields
    ------
    _Number
        One reading.

    """
    first, *groups = re.split(r"[^\d]", digits)
    if all(len(group) == _GROUP_SIZE for group in groups):
        yield _Number(float(first + "".join(groups)), 0.5)
    if groups and re.search(r"[.,]\d+$", digits) and all(len(group) == _GROUP_SIZE for group in groups[:-1]):
        *whole, decimals = groups
        yield _Number(float(f"{first}{''.join(whole)}.{decimals}"), 0.5 * 10.0 ** -len(decimals))


def _numbers(text: str) -> list[_Number]:
    numbers: list[_Number] = []
    for match in _NUMBER.finditer(text):
        exponent = float(f"1{match['exponent'] or ''}")
        # an unknown word after the number, such as "years", multiplies it by 1
        scales = {exponent, exponent * _UNITS.get((match["unit"] or "").lower(), 1.0)}
        # "59-61" is a range and "-8" is negative, so a dash gives both readings
        signs = (1.0, -1.0) if match["sign"] else (1.0,)
        numbers += [
            _Number(sign * scale * reading.value, scale * reading.half_unit)
            for reading, scale, sign in itertools.product(_readings(match["digits"]), scales, signs)
        ]
    return numbers


def _words(text: str) -> str:
    found: list[str] = re.findall(r"[^\W_]+", text.casefold())
    return f" {' '.join(found)} "


def _states(change: Change, words: str, numbers: Sequence[_Number], starts: Sequence[_Number]) -> bool:
    intervals = [(float(match["low"]), float(match["high"])) for match in _INTERVAL.finditer(change.to_value)]
    if not intervals:
        return _words(change.to_value) in words
    start_values = {number.value for number in starts}
    # an open end holds almost every number of a text, so only a closed bin counts a number inside it
    return any(
        number.names(low)
        or number.names(high)
        or (math.isfinite(high - low) and low <= number.value <= high and number.value not in start_values)
        for low, high in intervals
        for number in numbers
    )


def missing_targets(text: str, plans: Sequence[Sequence[Change]], *, translated: bool = False) -> list[MissingTarget]:
    """Find the changes whose target a text leaves out.

    Parameters
    ----------
    text: str
        The words of a counterfactual.
    plans: Sequence[Sequence[Change]]
        The changes of each plan that the text describes.
    translated: bool, default=False
        Whether the text is in another language than the facts. A translated text can translate a category, so the
        check then skips a category that holds no digit.

    Returns
    -------
    list[MissingTarget]
        The changes, in the order of the plans.

    Examples
    --------
    >>> plan = [Change("age", "50", "[20, 30)", 1.0, 0)]
    >>> missing_targets("Lower the age from 50.", [plan])[0].change.feature
    'age'
    >>> missing_targets("Lower the age from 50 to between 20 and 30.", [plan])
    []

    """
    changes = list(itertools.chain.from_iterable(plans))
    bare = _without_names(text, {change.feature for change in changes})
    words, numbers = _words(bare), _numbers(bare)
    starts = _numbers("; ".join(change.from_value for change in changes))
    return [
        MissingTarget(plan_number, change)
        for plan_number, plan in enumerate(plans, start=1)
        for change in plan
        if not _may_be_translated(change, translated=translated) and not _states(change, words, numbers, starts)
    ]


def _may_be_translated(change: Change, *, translated: bool) -> bool:
    return translated and not re.search(r"\d", change.to_value)


def leaked_keys(text: str, facts: str, feature_names: Iterable[str]) -> list[str]:
    """Find the keys of the facts, such as ``is_optimal``, that a text shows to its reader.

    Parameters
    ----------
    text: str
        The words of an explanation.
    facts: str
        The JSON text of its facts.
    feature_names: Iterable[str]
        The names of the features. A name that equals a key may stand in the text.

    Returns
    -------
    list[str]
        The keys, in the order of the facts.

    """
    shown = set(re.findall(r"\w+", text))
    names = set(feature_names)
    return [key for key in dict.fromkeys(_KEY.findall(facts)) if key in shown and key not in names]


def target_in_words(target: str) -> str:
    """Write the target of a change for a reader: ``[20, 30)`` becomes "a value from 20 to just below 30".

    Parameters
    ----------
    target: str
        The ``to_value`` of a change.

    Returns
    -------
    str
        The words. A category stays as it is.

    """
    match = _INTERVAL.fullmatch(target)
    if match is None:
        return target
    low, high = match["low"], match["high"]
    if low == "-inf":
        return f"a value below {high}"
    return f"{low} or more" if high == "inf" else f"a value from {low} to just below {high}"


def state_targets(missing: Sequence[MissingTarget], *, plan_count: int, translated: bool = False) -> str:
    """Write the changes that a text leaves out.

    Parameters
    ----------
    missing: Sequence[MissingTarget]
        The changes, at least one.
    plan_count: int
        The number of plans of the explanation. With more than one, each change names its plan.
    translated: bool, default=False
        Whether the explanation is in another language than English. The result then has numbers and names only.

    Returns
    -------
    str
        One sentence, or one line for each change of a translated text.

    """
    if translated:
        return "\n".join(
            f"{f'({item.plan_number}) ' if plan_count > 1 else ''}"
            f"{item.change.feature}: {item.change.from_value} \u2192 {item.change.to_value}"
            for item in missing
        )
    changes = [
        f"{item.change.feature} from {item.change.from_value} to {target_in_words(item.change.to_value)}"
        f"{f' in plan {item.plan_number}' if plan_count > 1 else ''}"
        for item in missing
    ]
    return f"The exact values that this text leaves out: {'; '.join(changes)}."
