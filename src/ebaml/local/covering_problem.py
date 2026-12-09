"""The covering problem of the local explanations: its numbers, the check of a set, and the reduction.

Two facts need the smallest set of features that makes several margins positive at the same time:

- the sufficient reason of a decision with several margins, such as "inside an interval";
- the counterfactual of a chosen class of a multiclass classifier.

``CoveringProblem`` holds the numbers of both. A solver of ``ebaml.local.covering_solvers`` finds a small sufficient
set and returns a ``Cover``. This module imports no solver library, so its code runs in a plain unit test.
"""

from collections.abc import Sequence

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.core.kernels import CoverCheck, cover_check, prune_cover
from ebaml.local.minimality import MinimalityStatus

# A solver cannot test a strict ">", so it asks each margin to reach this share of the size of the numbers of the
# margin. The greedy uses the same share for its deficits. Kernel K7 then checks ">" (``CoveringProblem.check``).
MARGIN_EPSILON = 1e-6


@attrs.frozen(order=True)
class Choice:
    """One picked alternative: the position of its group and its position in the group."""

    group: int
    alternative: int


def _rows_of_gains(worst: Sequence[float], groups: Sequence[Sequence[Sequence[float]]]) -> npt.NDArray[np.float64]:
    """Put the gains of every alternative in one array, one row for each alternative, group after group.

    Returns
    -------
    npt.NDArray[np.float64]
        The gains, one column for each margin.

    """
    rows = [list(gains) for alternatives in groups for gains in alternatives]
    return np.array(rows, dtype=np.float64).reshape(len(rows), len(worst))


def _first_rows(groups: Sequence[Sequence[Sequence[float]]]) -> list[int]:
    """Return the row of the first alternative of each group in the array of the gains.

    Returns
    -------
    list[int]
        One row for each group.

    """
    starts = [0]
    for alternatives in groups[:-1]:
        starts.append(starts[-1] + len(alternatives))
    return starts


@attrs.frozen
class CoveringProblem:
    """The numbers of a covering problem: margins, and groups of alternatives that raise them.

    A solution picks at most one alternative from each group, and it uses as few groups as it can. A set of picks is
    *sufficient* when, for every margin, the worst case of the margin plus the gains of the picked alternatives is
    positive.

    - The sufficient reason has one group for each feature, with one alternative: the feature keeps its value.
    - The counterfactual of a chosen class has one group for each feature, with one alternative for each plausible bin
      that is not the bin of the instance.

    Attributes
    ----------
    worst: Sequence[float]
        The worst case of each margin when no alternative is picked.
    groups: Sequence[Sequence[Sequence[float]]]
        ``groups[group][alternative][margin]`` is the gain of the alternative for the margin. A gain can be negative.
    costs: Sequence[Sequence[float]] | None
        ``costs[group][alternative]`` is the cost of the alternative, finite and above zero. With costs, a solution is a
        cheapest sufficient set instead of a smallest one (``proofs/papers/recourse/paper.typ``).
    max_changes: int | None
        The most picks of a solution, or ``None`` for no cap.

    Examples
    --------
    >>> problem = CoveringProblem([-1.0, -1.0], [[[2.0, 0.0]], [[0.0, 2.0]], [[1.5, 1.5]]])
    >>> problem.margins([Choice(2, 0)])
    [0.5, 0.5]

    """

    worst: Sequence[float]
    groups: Sequence[Sequence[Sequence[float]]]
    costs: Sequence[Sequence[float]] | None = None
    max_changes: int | None = None
    _gain_rows: npt.NDArray[np.float64] = attrs.field(
        init=False,
        repr=False,
        eq=False,
        default=attrs.Factory(lambda problem: _rows_of_gains(problem.worst, problem.groups), takes_self=True),
    )
    _row_starts: list[int] = attrs.field(
        init=False,
        repr=False,
        eq=False,
        default=attrs.Factory(lambda problem: _first_rows(problem.groups), takes_self=True),
    )

    @property
    def weighted(self) -> bool:
        """True if the problem asks for the cheapest set under costs or a cap, not for the smallest set."""
        return self.costs is not None or self.max_changes is not None

    def cost(self, choices: Sequence[Choice]) -> float:
        """Return the cost of the chosen alternatives: the sum of their costs, or their number with no costs.

        Parameters
        ----------
        choices: Sequence[Choice]
            The picked alternatives.

        Returns
        -------
        float
            The cost.

        """
        if self.costs is None:
            return float(len(choices))
        costs = self.costs
        return float(sum(costs[choice.group][choice.alternative] for choice in choices))

    def check(self, choices: Sequence[Choice]) -> CoverCheck:
        """Check the chosen alternatives with kernel K7.

        The sum of each margin runs in the order of ``choices``, so the same choices give the same floats every time.
        A certified check gives the sign of the exact sum of each margin (``rust_cover_check_certified`` in
        ``proofs/papers/local-explanations/paper.typ``). ``_rows`` raises ``IndexError`` for a choice that names a group
        or an alternative that the problem does not have.

        Parameters
        ----------
        choices: Sequence[Choice]
            The picked alternatives.

        Returns
        -------
        CoverCheck
            The margins, whether each one is above zero, and the flag of the certificate.


        """
        return cover_check(np.asarray(self.worst, dtype=np.float64), self._gain_rows, self._rows(choices))

    def prune(self, choices: Sequence[Choice]) -> list[Choice]:
        """Remove the picks that the set does not need, from the last pick to the first, with kernel K8.

        The result passes the check of kernel K7 if ``choices`` passes it. When every gain of the picks is at least
        zero, no pick of the result can be removed (``rust_prune_cover_minimal`` in
        ``proofs/papers/local-explanations/paper.typ``). A choice outside the problem raises ``IndexError``, as in
        ``check``.

        Parameters
        ----------
        choices: Sequence[Choice]
            The picked alternatives, at most one for each group.

        Returns
        -------
        list[Choice]
            The kept picks, in the order of ``choices``.


        """
        by_row = dict(zip(self._rows(choices), choices, strict=True))
        kept = prune_cover(np.asarray(self.worst, dtype=np.float64), self._gain_rows, list(by_row))
        return [by_row[row] for row in kept]

    def _rows(self, choices: Sequence[Choice]) -> list[int]:
        """Return the row of each choice in the array of the gains.

        Returns
        -------
        list[int]
            One row for each choice, in order.

        Raises
        ------
        IndexError
            If a choice names a group or an alternative that the problem does not have.

        """
        rows = []
        for choice in choices:
            if not 0 <= choice.alternative < len(self.groups[choice.group]):
                msg = f"Group {choice.group} has no alternative {choice.alternative}."
                raise IndexError(msg)
            rows.append(self._row_starts[choice.group] + choice.alternative)
        return rows

    def margins(self, choices: Sequence[Choice]) -> list[float]:
        """Return each margin when the chosen alternatives are picked, from kernel K7 (``check``).

        Parameters
        ----------
        choices: Sequence[Choice]
            The picked alternatives.

        Returns
        -------
        list[float]
            The worst case of each margin plus the gains of the choices.

        """
        return self.check(choices).margins

    def sufficient(self, choices: Sequence[Choice]) -> bool:
        """Tell whether every margin is positive when the chosen alternatives are picked.

        Parameters
        ----------
        choices: Sequence[Choice]
            The picked alternatives.

        Returns
        -------
        bool
            True if every margin is above zero. A margin of exactly zero is not enough, as a logit of zero is not the
            positive class.

        """
        return self.check(choices).sufficient

    @property
    def monotone(self) -> bool:
        """True if each group has one alternative and no gain is negative.

        Then a sufficient set exists if and only if the set of all groups is sufficient (``sufficient_mono`` in
        ``proofs/EBaMlProofs/LocalExplanations/Covering.lean``).
        """
        return all(
            len(alternatives) == 1 and all(gain >= 0 for gain in alternatives[0]) for alternatives in self.groups
        )

    @property
    def every_group(self) -> list[Choice]:
        """The first alternative of each group that has one."""
        return [Choice(group, 0) for group, alternatives in enumerate(self.groups) if alternatives]

    @property
    def scales(self) -> list[float]:
        """The size of the numbers of each margin: the largest absolute value of its worst case and its gains.

        A margin with only zeros has the scale ``1``, so that each scale can divide.
        """
        scales = []
        for margin, worst in enumerate(self.worst):
            size = max([abs(worst)] + [abs(gains[margin]) for alternatives in self.groups for gains in alternatives])
            scales.append(size if size > 0 else 1.0)
        return scales


@attrs.frozen
class Cover:
    """The alternatives that a solver picked.

    Attributes
    ----------
    choices: list[Choice]
        The picks, by the position of their group.
    guaranteed_margin: float
        The smallest margin when these alternatives are picked. It is positive.
    lower_bound: int
        No sufficient set has fewer picks than this. It is the LP relaxation of the problem, rounded up, when the solver
        has a backend for the LP, and ``1`` otherwise: the solver checks the empty set first. The LP bound depends on
        the tolerances of the LP solver.
    minimality: MinimalityStatus
        ``SOLVER_PROOF`` if the solver proved the set optimal, ``AT_LOWER_BOUND`` if its size equals ``lower_bound``,
        and ``UNPROVED`` otherwise. ``FLOAT_NEAR_TIE`` replaces each of them when a margin is too close to zero for
        the check of kernel K7 to certify its sign.

    """

    choices: list[Choice]
    guaranteed_margin: float
    lower_bound: int
    minimality: MinimalityStatus


def make_cover(problem: CoveringProblem, choices: Sequence[Choice], lower_bound: int, *, proved: bool) -> Cover:
    """Build the result of a solver from a sufficient set of picks.

    Parameters
    ----------
    problem: CoveringProblem
        The problem.
    choices: Sequence[Choice]
        A set of picks that the check of kernel K7 accepts.
    lower_bound: int
        The lower bound that the solver knows.
    proved: bool
        True if the solver proved that no smaller set is sufficient.

    Returns
    -------
    Cover
        The picks by group, their smallest margin, the bound, and ``minimality``. A size at the bound is
        ``AT_LOWER_BOUND``, whether or not the solver also proved the set. A check that kernel K7 does not certify
        is ``FLOAT_NEAR_TIE``.

    """
    ordered = sorted(choices)
    if len(ordered) <= lower_bound:
        minimality = MinimalityStatus.AT_LOWER_BOUND
    elif proved:
        minimality = MinimalityStatus.SOLVER_PROOF
    else:
        minimality = MinimalityStatus.UNPROVED
    return _certified_cover(problem, ordered, lower_bound, minimality)


def _certified_cover(
    problem: CoveringProblem,
    ordered: list[Choice],
    lower_bound: int,
    minimality: MinimalityStatus,
) -> Cover:
    """Build a cover, and report ``FLOAT_NEAR_TIE`` if kernel K7 does not certify the check of the picks.

    Returns
    -------
    Cover
        The picks, their smallest margin, the bound, and ``minimality`` or ``FLOAT_NEAR_TIE``.

    """
    check = problem.check(ordered)
    status = minimality if check.certified else MinimalityStatus.FLOAT_NEAR_TIE
    return Cover(ordered, min(check.margins), lower_bound, status)


def reduce_problem(problem: CoveringProblem) -> list[list[int]]:
    """Remove the alternatives that no smallest set needs, and return the positions that stay.

    Two rules remove an alternative. Each keeps the smallest size and the existence of a sufficient set (Corollary 5 of
    ``proofs/papers/local-explanations/paper.typ``, checked in ``proofs/EBaMlProofs/Recourse/Reduction.lean``):

    - An alternative with no positive gain: a set without it has margins at least as large, and one pick fewer.
    - An alternative that another alternative of its own group dominates: the other one has a gain at least as large
      for every margin. A set swaps one for the other, with the same size. Of two equal alternatives, the one with the
      lower position stays.

    The rules do not compare alternatives of different groups. Two features with the same gains may both be needed,
    so the removal of one of them can make every set insufficient.

    Parameters
    ----------
    problem: CoveringProblem
        The problem.

    Returns
    -------
    list[list[int]]
        For each group, the positions of the alternatives that stay, in order.

    Examples
    --------
    >>> reduce_problem(CoveringProblem([-1.0], [[[2.0], [1.0], [2.0]], [[0.0]], [[-1.0]]]))
    [[0], [], []]

    """
    kept: list[list[int]] = []
    for alternatives in problem.groups:
        useful = [index for index, gains in enumerate(alternatives) if any(gain > 0 for gain in gains)]
        kept.append([
            index
            for index in useful
            if not any(_dominates(alternatives[other], alternatives[index], other < index) for other in useful)
        ])
    return kept


def _dominates(stronger: Sequence[float], weaker: Sequence[float], stronger_first: bool) -> bool:  # ruff: ignore[boolean-type-hint-positional-argument] -- a private predicate, called with the comparison of the positions
    """Tell whether ``stronger`` makes ``weaker`` useless: a gain at least as large for every margin.

    Returns
    -------
    bool
        True if every gain of ``stronger`` is at least the gain of ``weaker``, and the two differ or ``stronger`` comes
        first.

    """
    at_least = all(strong >= weak for strong, weak in zip(stronger, weaker, strict=True))
    return at_least and (stronger_first or list(stronger) != list(weaker))


def make_weighted_cover(problem: CoveringProblem, choices: Sequence[Choice], *, proved: bool) -> Cover:
    """Build the result of a search for a cheapest set under costs or a cap.

    The size of a cheapest set says nothing about its cost, so the result is never ``AT_LOWER_BOUND``. Its lower bound
    is the number of picks that every sufficient set needs when the empty set is not sufficient: ``1``.

    Parameters
    ----------
    problem: CoveringProblem
        The problem.
    choices: Sequence[Choice]
        A set of picks that the check of kernel K7 accepts, within the cap.
    proved: bool
        True if the solver proved that no sufficient set within the cap is cheaper.

    Returns
    -------
    Cover
        The picks by group, their smallest margin, the bound, and ``minimality``: ``SOLVER_PROOF`` or ``UNPROVED``, or
        ``FLOAT_NEAR_TIE`` if kernel K7 does not certify the check of the picks.

    """
    ordered = sorted(choices)
    minimality = MinimalityStatus.SOLVER_PROOF if proved else MinimalityStatus.UNPROVED
    return _certified_cover(problem, ordered, 1 if ordered else 0, minimality)
