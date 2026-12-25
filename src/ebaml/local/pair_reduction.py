"""The atoms that a cheapest plan can need, for a model with pair terms and one condition on the margin.

``ebaml.local.cost_reduction`` removes a bin of an additive model when each plan with that bin costs more than a known
plan. This module applies the same Lagrangian bound to a model with pair terms, where the gain of a bin depends on the
other features. A plan is an assignment of one atom to each feature, and it reaches the claim when its *shortfall*, a
``PairSum``, is not positive. For a price of zero or more, the cost of such a plan is at least its cost plus the price
times its shortfall. The lowest value of that sum over the assignments with an atom is then a lower bound on the cost of
each plan with that atom (``PairSum.lowest_with_each``). If the bound is above the cost of a known plan, no cheapest
plan has the atom.

A differential test compares the cheapest plan of the smaller program with an enumeration of every plan. No Lean
theorem covers this reduction.
"""

from collections.abc import Sequence

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.local.pair_elimination import PairSum

# The bound and the cost of the known plan are sums of floats. An atom goes only if its bound is above the cost by this
# share, so that rounding never removes an atom of a cheapest plan.
_COST_TOLERANCE = 1e-7
# Each step of the search of the price finds a new corner of a convex curve, and a few steps reach the best price.
# Fewer steps only give a weaker bound.
_MOST_PRICES = 40
# The best price for all the plans is not the best one for the plans with a given atom. So the bound of each atom is
# also taken at these shares of the price, and the bound at the price itself comes first, because it removes the most.
_PRICE_SHARES = (1.0, 0.5, 0.8, 1.25, 2.0)


@attrs.frozen
class PlanProblem:
    """The search for a cheapest plan, with one condition on the margin.

    Attributes
    ----------
    costs: list[npt.NDArray[np.float64]]
        For each feature, the cost of each of its atoms. The atom of the instance costs nothing.
    changes: list[npt.NDArray[np.bool_]]
        For each feature, whether each atom is a change.
    shortfall: PairSum
        How much an assignment misses the claim by. A plan has a shortfall of zero or less.
    max_changes: int | None
        The most changes of a plan, or ``None`` for no limit.

    """

    costs: list[npt.NDArray[np.float64]]
    changes: list[npt.NDArray[np.bool_]]
    shortfall: PairSum
    max_changes: int | None

    def cost(self, selection: Sequence[int]) -> float:
        """Add up the cost of an assignment.

        Parameters
        ----------
        selection: Sequence[int]
            The position of the atom of each feature.

        Returns
        -------
        float
            The cost.

        """
        return sum(float(costs[choice]) for costs, choice in zip(self.costs, selection, strict=True))

    def keeps_the_cap(self, selection: Sequence[int]) -> bool:
        """Tell whether an assignment has at most ``max_changes`` changes.

        Parameters
        ----------
        selection: Sequence[int]
            The position of the atom of each feature.

        Returns
        -------
        bool
            True without a cap.

        """
        count = sum(bool(changes[choice]) for changes, choice in zip(self.changes, selection, strict=True))
        return self.max_changes is None or count <= self.max_changes


@attrs.frozen
class _Point:
    """An assignment with its cost and its shortfall."""

    selection: list[int]
    cost: float
    shortfall: float


@attrs.frozen
class _Prices:
    """The price with the best bound, and the assignments that the search met."""

    price: float
    met: list[_Point]


def _point(problem: PlanProblem, selection: list[int]) -> _Point:
    return _Point(selection, problem.cost(selection), problem.shortfall.total(selection))


def _search_price(problem: PlanProblem) -> _Prices | None:
    """Search the price that gives the highest lower bound on the cost of a plan.

    Two assignments stand on both sides of the claim: a cheap one that misses it, and one that reaches it. The price
    that makes them equal gives either a better assignment for one side, or the proof that no price is better.

    Returns
    -------
    _Prices | None
        The price and the assignments, or None if there is nothing to reduce: no assignment reaches the claim, or the
        assignment that costs nothing reaches it.

    """
    free = _point(problem, [int(costs.argmin()) for costs in problem.costs])
    reaching = _point(problem, problem.shortfall.lowest())
    if reaching.shortfall > 0 or free.shortfall <= 0:
        return None
    missing = free
    met = [free, reaching]
    price = 0.0
    for _ in range(_MOST_PRICES):
        price = (reaching.cost - missing.cost) / (missing.shortfall - reaching.shortfall)
        found = _point(problem, problem.shortfall.scaled(price).with_costs(problem.costs).lowest())
        level = missing.cost + price * missing.shortfall
        if found.cost + price * found.shortfall >= level - _COST_TOLERANCE * max(1.0, abs(level)):
            break
        met.append(found)
        if found.shortfall <= 0:
            reaching = found
        else:
            missing = found
    return _Prices(price, met)


def _improve(problem: PlanProblem, start: _Point) -> float:
    """Move one feature at a time to the cheapest assignment that reaches the claim, until no move is cheaper.

    Returns
    -------
    float
        The cost of the plan that the moves end at, or infinity if they end at no plan.

    """
    selection = list(start.selection)
    known = start.cost if start.shortfall <= 0 else np.inf
    while True:
        cost, shortfall = problem.cost(selection), problem.shortfall.total(selection)
        best = known
        move: tuple[int, int] | None = None
        for feature, costs in enumerate(problem.costs):
            after = np.where(
                shortfall + problem.shortfall.moves(selection, feature) <= 0,
                cost + costs - costs[selection[feature]],
                np.inf,
            )
            choice = int(after.argmin())
            # a move must save more than the rounding of the sums, so that the loop ends
            if after[choice] < best - _COST_TOLERANCE * max(1.0, abs(cost)):
                best, move = float(after[choice]), (feature, choice)
        if move is None:
            return known if problem.keeps_the_cap(selection) else np.inf
        selection[move[0]] = move[1]
        known = best


def atoms_of_cheapest_plans(problem: PlanProblem) -> list[npt.NDArray[np.intp]]:
    """Remove the atoms that no cheapest plan needs, and return the positions of the atoms that stay.

    A cap on the changes only makes plans more expensive, so the bound holds under a cap too, and the known plan must
    keep the cap.

    Parameters
    ----------
    problem: PlanProblem
        The costs, the shortfall and the cap.

    Returns
    -------
    list[npt.NDArray[np.intp]]
        For each feature, the positions of the atoms that stay, in order. Every atom stays if no plan is known, or if
        the elimination is too large (``PairSum.fits``).

    Examples
    --------
    The second feature reaches the claim for less than the third atom of the first feature:

    >>> costs = [np.array([0.0, 1.0, 9.0]), np.array([0.0, 2.0])]
    >>> shortfall = PairSum(4.0, [np.array([0.0, -1.0, -4.0]), np.array([0.0, -4.0])], [])
    >>> problem = PlanProblem(costs, [cost > 0 for cost in costs], shortfall, max_changes=None)
    >>> [positions.tolist() for positions in atoms_of_cheapest_plans(problem)]
    [[0], [1]]

    """
    everything = [np.arange(len(costs), dtype=np.intp) for costs in problem.costs]
    prices = _search_price(problem) if problem.shortfall.fits() else None
    if prices is None:
        return everything
    known = min(_improve(problem, point) for point in prices.met)
    if not np.isfinite(known):
        return everything
    limit = known + _COST_TOLERANCE * max(1.0, known)
    kept = everything
    for share in _PRICE_SHARES:
        # the bound of a price holds for every plan, so the next price reads only the atoms that are left
        costs = [feature_costs[positions] for feature_costs, positions in zip(problem.costs, kept, strict=True)]
        bounds = problem.shortfall.restricted(kept).scaled(share * prices.price).with_costs(costs).lowest_with_each()
        kept = [positions[lowest <= limit] for positions, lowest in zip(kept, bounds, strict=True)]
    return kept
