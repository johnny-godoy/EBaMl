"""The alternatives that a cheapest set can need, for a covering problem with costs and one margin.

A feature with many bins gives the integer program one variable for each bin, and most of them cannot be part of a
cheapest set. Two rules remove such alternatives before the solver starts, and the smaller program has the same
smallest cost (``proofs/papers/recourse/paper.typ``, section "The reduction for costs"):

- An alternative that another one of its group beats: the other one costs no more and gains no less.
- An alternative that makes every set too expensive. A price for each unit of the margin gives a lower bound on the cost
  of each set that picks the alternative (the Lagrangian bound). If the bound is above the cost of a known set, no
  cheapest set picks the alternative.

``MipCover`` applies them. The kernel K7 still checks the set that the solver returns.
"""

from collections.abc import Sequence
from itertools import starmap

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.local.covering_problem import CoveringProblem, reduce_problem

# The lower bound and the cost of the known set are sums of floats. An alternative goes only if its bound is above the
# cost by this share, so that rounding never removes an alternative of a cheapest set.
_COST_TOLERANCE = 1e-7
# The known set must pass the need by this share, so that it is a set of the program of the solver too.
_NEED_TOLERANCE = 1e-9
# The halvings of the interval of the price. After them, the price is exact to the accuracy that the bound needs.
_PRICE_STEPS = 40
_LARGEST_PRICE = 1e12


@attrs.frozen
class _Group:
    """The alternatives of one group that no other alternative of the group beats, from the cheapest to the dearest."""

    positions: npt.NDArray[np.intp]
    gains: npt.NDArray[np.float64]
    costs: npt.NDArray[np.float64]

    def reduced_costs(self, price: float) -> npt.NDArray[np.float64]:
        """Take the value of each gain at a price from the cost of its alternative.

        Returns
        -------
        npt.NDArray[np.float64]
            One number for each alternative.

        """
        return self.costs - price * self.gains


@attrs.frozen
class _Selection:
    """A set of picks: for each picked group, the index of its alternative, with the total gain and cost."""

    picks: dict[int, int]
    gain: float
    cost: float


def frontier(gains: npt.NDArray[np.float64], costs: npt.NDArray[np.float64]) -> npt.NDArray[np.intp]:
    """Find the alternatives of a group with one margin that gain more than each one that costs no more.

    Kernel K9 compares each pair of alternatives, which is slow for a feature with many bins. For one margin, one sort
    by the cost finds the same alternatives, and the kernel then reads only these.

    Parameters
    ----------
    gains: npt.NDArray[np.float64]
        The gain of each alternative.
    costs: npt.NDArray[np.float64]
        The cost of each alternative.

    Returns
    -------
    npt.NDArray[np.intp]
        The positions, in order.

    Examples
    --------
    The third alternative costs more than the first and gains less:

    >>> frontier(np.array([2.0, 3.0, 1.0]), np.array([1.0, 2.0, 1.5])).tolist()
    [0, 1]

    """
    # of equal alternatives, the sort puts the one with the lowest position first, and only that one stays
    order = np.lexsort((np.arange(len(gains)), -gains, costs))
    sorted_gains = gains[order]
    best_before = np.maximum.accumulate(np.concatenate([[0.0], sorted_gains]))[:-1]
    return np.sort(order[sorted_gains > best_before])


def _candidates(problem: CoveringProblem, costs: Sequence[Sequence[float]]) -> list[list[int]]:
    """List the alternatives that kernel K9 must compare: with one margin, those on the frontier of their group.

    Returns
    -------
    list[list[int]]
        For each group, the positions in order.

    """
    if len(problem.worst) > 1:
        return [[position for position, _ in enumerate(alternatives)] for alternatives in problem.groups]
    rows = problem.group_rows
    gains = problem.gain_rows[:, 0]
    return [
        frontier(gains[rows == group], np.array(group_costs, dtype=float)).tolist()
        for group, group_costs in enumerate(costs)
    ]


def _undominated(problem: CoveringProblem, costs: Sequence[Sequence[float]]) -> list[list[int]]:
    """Remove each alternative that another one of its group beats, and each one with no gain, with kernel K9.

    The negative cost is one more column of the gains. An alternative dominates another one in that problem if and only
    if it gains no less for every margin and costs no more (``exists_kept_cost`` in
    ``proofs/EBaMlProofs/Recourse/CostReduction.lean``).

    Returns
    -------
    list[list[int]]
        For each group, the positions of the alternatives that stay, in order.

    """
    candidates = _candidates(problem, costs)
    groups = [
        [[*alternatives[position], -group_costs[position]] for position in positions]
        for alternatives, group_costs, positions in zip(problem.groups, costs, candidates, strict=True)
    ]
    kept = reduce_problem(CoveringProblem([*problem.worst, 0.0], groups))
    return [[positions[index] for index in group_kept] for positions, group_kept in zip(candidates, kept, strict=True)]


def _by_cost(alternatives: Sequence[Sequence[float]], costs: Sequence[float], kept: Sequence[int]) -> _Group:
    """Sort the kept alternatives of a group of a problem with one margin by their cost.

    Returns
    -------
    _Group
        The alternatives. No alternative beats another one, so the gains go up with the costs.

    """
    positions = np.array(sorted(kept, key=lambda position: costs[position]), dtype=np.intp)
    gains = np.array([alternatives[position][0] for position in positions], dtype=float)
    return _Group(positions, gains, np.array([costs[position] for position in positions], dtype=float))


def _cheapest_at(groups: Sequence[_Group], price: float) -> _Selection:
    """Pick in each group the alternative with the lowest reduced cost, if that cost is negative.

    Returns
    -------
    _Selection
        The picks. Their reduced costs add up to the least value that any set has at this price.

    """
    picks = {}
    for index, group in enumerate(groups):
        reduced = group.reduced_costs(price)
        if reduced.size and reduced.min() < 0:
            picks[index] = int(reduced.argmin())
    return _selection(groups, picks)


def _selection(groups: Sequence[_Group], picks: dict[int, int]) -> _Selection:
    return _Selection(
        picks,
        sum(float(groups[index].gains[pick]) for index, pick in picks.items()),
        sum(float(groups[index].costs[pick]) for index, pick in picks.items()),
    )


def _without_waste(groups: Sequence[_Group], selection: _Selection, need: float) -> _Selection:
    """Drop each pick that the need does not ask for, else take the cheapest alternative that is still enough.

    Returns
    -------
    _Selection
        A set that gains at least the need and costs no more than ``selection``.

    """
    picks = dict(selection.picks)
    gain = selection.gain
    for index in sorted(picks, key=lambda index: -groups[index].costs[picks[index]]):
        group = groups[index]
        others = gain - float(group.gains[picks[index]])
        if others >= need:
            del picks[index]
            gain = others
            continue
        # the gains go up with the costs, so the first alternative that is enough is the cheapest one
        picks[index] = int(np.flatnonzero(others + group.gains >= need)[0])
        gain = others + float(group.gains[picks[index]])
    return _selection(groups, picks)


@attrs.frozen
class _Bounds:
    """The price with the best lower bound on the cost of a set, and the cost of the cheapest set found."""

    price: float
    known_cost: float


def _bounds(groups: Sequence[_Group], need: float, max_changes: int | None) -> _Bounds | None:
    """Search the price at which the cheapest picks just reach the need.

    Returns
    -------
    _Bounds | None
        The price and the cost of the cheapest set found that keeps the cap, infinite if none does. None if the
        largest gains together do not pass the need.

    """
    enough = need + _NEED_TOLERANCE * max(1.0, abs(need))
    high = 1.0
    while _cheapest_at(groups, high).gain < enough:
        high *= 4.0
        if high > _LARGEST_PRICE:
            return None
    low = 0.0
    known_cost = np.inf
    for _ in range(_PRICE_STEPS):
        selection = _without_waste(groups, _cheapest_at(groups, high), enough)
        if max_changes is None or len(selection.picks) <= max_changes:
            known_cost = min(known_cost, selection.cost)
        # halve the interval until a lower price is enough too
        price = (low + high) / 2
        if _cheapest_at(groups, price).gain >= enough:
            high = price
        else:
            low = price
    return _Bounds(high, known_cost)


def reduce_weighted(problem: CoveringProblem, *, epsilon: float) -> list[list[int]]:
    """Remove the alternatives that no cheapest set needs, and return the positions that stay.

    The first rule holds for every problem with costs. The second rule needs one price, so it applies to one margin. A
    cap only makes sets more expensive, so the lower bound holds under a cap too, and the known set must keep the cap.

    Parameters
    ----------
    problem: CoveringProblem
        The problem, with costs.
    epsilon: float
        The least value that the solver asks of the scaled margin (``build_model``). The reduction uses the same need,
        so a set exists in the smaller program if and only if one exists in the full program.

    Returns
    -------
    list[list[int]]
        For each group, the positions of the alternatives that stay, in order.

    Examples
    --------
    The second alternative costs more than the first and gains less, and the second group is too expensive:

    >>> problem = CoveringProblem([-1.0], [[[2.0], [1.5]], [[2.0]]], costs=[[1.0, 2.0], [5.0]])
    >>> reduce_weighted(problem, epsilon=0.0)
    [[0], []]

    """
    costs = problem.costs or [[1.0 for _ in alternatives] for alternatives in problem.groups]
    kept = _undominated(problem, costs)
    if len(problem.worst) != 1:
        return kept
    groups = list(starmap(_by_cost, zip(problem.groups, costs, kept, strict=True)))
    (worst,), (scale,) = problem.worst, problem.scales
    need = epsilon * scale - worst
    bounds = _bounds(groups, need, problem.max_changes)
    if bounds is None:
        return kept
    reduced = [group.reduced_costs(bounds.price) for group in groups]
    least = [float(group.min(initial=0.0)) for group in reduced]
    lower_bound = bounds.price * need + sum(least)
    limit = bounds.known_cost + _COST_TOLERANCE * max(1.0, bounds.known_cost)
    return [
        sorted(group.positions[lower_bound - group_least + group_reduced <= limit].tolist())
        for group, group_reduced, group_least in zip(groups, reduced, least, strict=True)
    ]
