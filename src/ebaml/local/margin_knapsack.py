"""The cheapest set of a covering problem with costs, one margin and no cap on the number of picks.

Such a problem is a knapsack problem in which each group gives at most one item. The search goes through the groups one
after another and keeps the *partial sets*: the picks from the groups so far. It drops a partial set in two cases:

- Another partial set costs no more and gains no less. Any picks from the other groups fit both, so the other one is
  as good.
- Its cost plus a lower bound on the picks that it still needs is above the cost of a known set. The bound is the one of
  a price for a unit of the margin (Theorem ``price_bound`` in ``proofs/EBaMlProofs/Recourse/CostReduction.lean``),
  for the groups that are left. It holds for each price, so the search uses the best one of a grid.

The number of partial sets can grow fast, because the problem is NP-hard. If it grows past a limit, the search gives up.
"""

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.local.covering_backend import ModelResult, ModelStatus
from ebaml.local.covering_problem import CoveringProblem

type _Floats = npt.NDArray[np.float64]

# A partial set goes only if its bound is above the cost of the known set by this share, as in ``cost_reduction``.
_COST_TOLERANCE = 1e-7
# The scaled margins are about 1. A known set must pass its need by this, so that rounding does not make it fail.
_GAIN_TOLERANCE = 1e-12
# The prices, as multiples of the price at which the best picks reach the margin.
_PRICE_FACTORS = np.append(0.0, np.geomspace(0.2, 8.0, 48))
_PRICE_STEPS = 40
_MOST_DOUBLINGS = 200
# The most partial sets that one group may make, and how many of them the search makes at once.
_MOST_SETS = 5_000_000
_SLICE_SETS = 100_000


@attrs.frozen
class _Offer:
    """The alternatives of a group that raise the margin: their rows, costs and scaled gains."""

    rows: npt.NDArray[np.intp]
    costs: _Floats
    gains: _Floats

    def reduced_costs(self, prices: _Floats) -> _Floats:
        """Subtract the price of the gain from each cost.

        Returns
        -------
        npt.NDArray[np.float64]
            One row for each price, and one column for each alternative.

        """
        return self.costs - prices[:, np.newaxis] * self.gains


@attrs.frozen
class _Group:
    """The alternatives of a group and the best pick at each price.

    At a price, the best pick has the least cost minus the price of its gain. The group has no pick if none is below 0.
    """

    offer: _Offer
    least: _Floats
    best_costs: _Floats
    best_gains: _Floats

    @classmethod
    def at_prices(cls, offer: _Offer, prices: _Floats) -> "_Group":
        """Find the best pick at each price.

        Returns
        -------
        _Group
            The group.

        """
        reduced = offer.reduced_costs(prices)
        best = reduced.argmin(axis=1)
        least = reduced.min(axis=1)
        picked = least < 0
        return cls(
            offer,
            np.minimum(least, 0.0),
            np.where(picked, offer.costs[best], 0.0),
            np.where(picked, offer.gains[best], 0.0),
        )

    def within(self, prices: _Floats, bounds: _Floats, limit: float) -> "_Group":
        """Drop the alternatives that make each set dearer than a limit.

        Returns
        -------
        _Group
            The group with the alternatives that stay. The best picks stay as they are, because they are still a bound.

        """
        offer, reduced = self.offer, self.offer.reduced_costs(prices)
        stays = (bounds[:, np.newaxis] + reduced - self.least[:, np.newaxis]).max(axis=0) <= limit
        return attrs.evolve(self, offer=_Offer(offer.rows[stays], offer.costs[stays], offer.gains[stays]))


@attrs.frozen
class _Rest:
    """What the groups that are left can add, at each price: the sums over their best picks."""

    prices: _Floats
    least: _Floats
    costs: _Floats
    gains: _Floats

    @classmethod
    def of(cls, prices: _Floats, groups: list[_Group]) -> "_Rest":
        """Add up the best picks of the groups.

        Returns
        -------
        _Rest
            The sums.

        """
        zero = np.zeros(len(prices))
        return cls(
            prices,
            sum((group.least for group in groups), zero),
            sum((group.best_costs for group in groups), zero),
            sum((group.best_gains for group in groups), zero),
        )

    def least_costs(self, missing: _Floats) -> _Floats:
        """Bound the cost of the picks that add a gain. The bound of each price holds, so the choice of one is free.

        Returns
        -------
        npt.NDArray[np.float64]
            One bound for each gain.

        """
        # the bound of a price is a line in the gain, and the next price is better from the point where the lines cross
        crossings = -np.diff(self.least) / np.diff(self.prices)
        chosen = np.searchsorted(np.maximum.accumulate(crossings), missing)
        return np.maximum(self.prices[chosen] * missing + self.least[chosen], 0.0)

    def known_cost(self, costs: _Floats, missing: _Floats) -> float:
        """Complete each partial set with the best picks of the least price that gives enough gain.

        Returns
        -------
        float
            The least cost of these sets, or infinity if none is enough.

        """
        enough = np.searchsorted(np.maximum.accumulate(self.gains), missing + _GAIN_TOLERANCE)
        complete = enough < len(self.gains)
        return float((costs[complete] + self.costs[enough[complete]]).min(initial=np.inf))


@attrs.frozen
class _PartialSets:
    """The partial sets in the order of their costs, where each one comes from, and the cost of the best known set.

    ``origins`` is the position of the set before the group, times the number of picks of the group with the empty one,
    plus the pick.
    """

    costs: _Floats
    gains: _Floats
    origins: npt.NDArray[np.intp]
    known_cost: float

    def extend(self, offer: _Offer, need: float, rest: _Rest) -> "_PartialSets":
        """Add each pick of a group, or none, to each set, and drop the sets that no cheapest set needs.

        Returns
        -------
        _PartialSets
            The sets that stay.

        """
        pick_count = len(offer.rows) + 1
        slice_length = max(1, _SLICE_SETS // pick_count)
        known_cost = self.known_cost
        kept: list[tuple[_Floats, _Floats, npt.NDArray[np.intp]]] = []
        set_count = len(self.costs)
        for start in range(0, set_count, slice_length):
            part = slice(start, start + slice_length)
            costs = np.add.outer(self.costs[part], np.append(0.0, offer.costs)).ravel()
            gains = np.add.outer(self.gains[part], np.append(0.0, offer.gains)).ravel()
            missing = need - gains
            known_cost = min(known_cost, rest.known_cost(costs, missing))
            stays = np.flatnonzero(costs + rest.least_costs(missing) <= _limit(known_cost))
            kept.append((costs[stays], gains[stays], stays + start * pick_count))
        costs, gains, origins = (np.concatenate(parts) for parts in zip(*kept, strict=True))
        # in the order of the costs, a set stays if it gains more than each set before it
        order = np.lexsort((-gains, costs))
        most_before = np.maximum.accumulate(np.append(-np.inf, gains[order]))[:-1]
        order = order[gains[order] > most_before]
        return _PartialSets(costs[order], gains[order], origins[order], known_cost)


def _limit(known_cost: float) -> float:
    return known_cost + _COST_TOLERANCE * max(1.0, known_cost)


def _enough_price(offers: list[_Offer], need: float) -> float | None:
    """Find a low price at which the best picks reach the margin.

    Returns
    -------
    float | None
        The price, or None if the search finds none, which rounding can cause for a margin that only just exists.

    """

    def enough(price: float) -> bool:
        single = np.array([price])
        best = [_Group.at_prices(offer, single).best_gains[0] for offer in offers]
        return bool(sum(best) >= need + _GAIN_TOLERANCE)

    high = 1.0
    for _ in range(_MOST_DOUBLINGS):
        if enough(high):
            break
        high *= 2
    else:
        return None
    low = 0.0
    for _ in range(_PRICE_STEPS):
        middle = (low + high) / 2
        low, high = (low, middle) if enough(middle) else (middle, high)
    return high


def _trace_back(steps: list[tuple[_PartialSets, _Offer]], position: int) -> list[int]:
    """Follow a set back through the groups.

    Returns
    -------
    list[int]
        The rows of its picks, in order.

    """
    rows: list[int] = []
    for step, offer in reversed(steps):
        position, pick = divmod(int(step.origins[position]), len(offer.rows) + 1)
        if pick:
            rows.append(int(offer.rows[pick - 1]))
    return sorted(rows)


def _offers(problem: CoveringProblem, scale: float) -> list[_Offer]:
    """Collect the alternatives that raise the margin. A pick that does not raise it only adds its cost.

    Returns
    -------
    list[_Offer]
        One offer for each group that has such an alternative, with the gains divided by the scale.

    """
    costs, gains = problem.cost_rows, problem.gain_rows[:, 0] / scale
    useful = np.flatnonzero(gains > 0)
    starts = np.flatnonzero(np.diff(problem.group_rows[useful])) + 1
    pieces = np.split(useful, starts) if len(useful) else []
    return [_Offer(rows, costs[rows], gains[rows]) for rows in pieces]


def _search(problem: CoveringProblem, groups: list[_Group], prices: _Floats, need: float) -> ModelResult | None:
    """Go through the groups, and keep the partial sets that a cheapest set can start with.

    Returns
    -------
    ModelResult | None
        The cheapest set, or None if a group makes too many partial sets.

    """
    rest = _Rest.of(prices, groups)
    known_cost = rest.known_cost(np.zeros(1), np.array([need]))
    bounds = prices * need + rest.least
    groups = [group.within(prices, bounds, _limit(known_cost)) for group in groups]
    # the groups with few alternatives come first, so the sets stay few until the bounds are sharp
    groups = sorted((group for group in groups if len(group.offer.rows)), key=lambda group: len(group.offer.rows))
    partial = _PartialSets(np.zeros(1), np.zeros(1), np.zeros(1, dtype=np.intp), known_cost)
    steps: list[tuple[_PartialSets, _Offer]] = []
    for position, group in enumerate(groups, start=1):
        if len(partial.costs) * (len(group.offer.rows) + 1) > _MOST_SETS:
            return None
        # a better known set rules out more alternatives
        offer = group.within(prices, bounds, _limit(partial.known_cost)).offer
        partial = partial.extend(offer, need, _Rest.of(prices, groups[position:]))
        steps.append((partial, offer))
    # the known set or a cheaper one is always left, and the first set that is enough costs the least
    cheapest = int(np.flatnonzero(partial.gains >= need)[0])
    picks = problem.choices_of(_trace_back(steps, cheapest))
    return ModelResult(ModelStatus.OPTIMAL, picks, float(partial.costs[cheapest]))


def cheapest_of_one_margin(problem: CoveringProblem, *, epsilon: float) -> ModelResult | None:
    """Find the cheapest set of a problem with one margin and no cap.

    Parameters
    ----------
    problem: CoveringProblem
        The problem. Its worst case must be below ``epsilon``, so that a set has a pick.
    epsilon: float
        The least value of the scaled margin, as in ``build_model``.

    Returns
    -------
    ModelResult | None
        ``OPTIMAL`` with the picks, or ``INFEASIBLE`` if all the gains together are too small. None if the search gives
        up, because the problem has too many partial sets or a margin that only rounding decides.

    Examples
    --------
    Two cheap changes cost less than the one that is enough alone:

    >>> problem = CoveringProblem([-3.0], [[[2.0], [4.0]], [[2.0]]], costs=[[1.0, 5.0], [2.0]])
    >>> [(pick.group, pick.alternative) for pick in cheapest_of_one_margin(problem, epsilon=0.0).picks]
    [(0, 0), (1, 0)]

    """
    (worst,), (scale,) = problem.worst, problem.scales
    need = epsilon - worst / scale
    offers = _offers(problem, scale)
    if sum(float(offer.gains.max()) for offer in offers) < need:
        return ModelResult(ModelStatus.INFEASIBLE)
    price = _enough_price(offers, need)
    if price is None:
        return None
    prices = price * np.unique(np.append(_PRICE_FACTORS, 1.0))
    return _search(problem, [_Group.at_prices(offer, prices) for offer in offers], prices, need)
