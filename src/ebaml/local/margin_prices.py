"""The alternatives that a cheapest set can need, for a covering problem with costs and several margins.

With one margin, ``ebaml.local.cost_reduction`` compares the alternatives of a group and removes most of them. With many
margins, such as one for each outer bag, an alternative is almost never better than another one in every margin. The
prices still work: a set that reaches every margin also reaches each sum of the margins with weights that are not
negative. That sum is one margin, so the lower bound of a price (Theorem ``price_bound`` in
``proofs/EBaMlProofs/Recourse/CostReduction.lean``, with the price 1) holds for it.

The search of the prices ends early, and any prices give a true bound, so a poor end only leaves more alternatives.
"""

import itertools

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.local.covering_problem import CoveringProblem

# An alternative goes only if its bound is above the cost of the known set by this share, as in ``cost_reduction``.
_COST_TOLERANCE = 1e-7
_MOST_STEPS = 400
# A step of the search counts as progress when the bound rises by this share.
_LEAST_PROGRESS = 1e-4
# The search halves its step after this many steps with no progress, and ends at the least step.
_PATIENCE = 8
_LEAST_STEP = 1e-3
# The scaled margins are about 1, so a smaller squared distance from the needs is rounding noise.
_LEAST_DISTANCE = 1e-18


@attrs.frozen
class _Rows:
    """The alternatives of a problem as arrays, group after group, and the first row of each group that has any."""

    gains: npt.NDArray[np.float64]
    costs: npt.NDArray[np.float64]
    starts: npt.NDArray[np.intp]

    def reduced(self, prices: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Take the value of the gains of each alternative at the prices from its cost.

        Returns
        -------
        npt.NDArray[np.float64]
            One number for each row.

        """
        return self.costs - self.gains @ prices

    def least(self, reduced: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Find the least reduced cost of each group, where a group with no pick has zero.

        Returns
        -------
        npt.NDArray[np.float64]
            One number for each group.

        """
        return np.minimum(np.minimum.reduceat(reduced, self.starts), 0.0)

    def picked_gains(
        self,
        reduced: npt.NDArray[np.float64],
        least: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Add up the gains of the first alternative with the least reduced cost of each group that has a pick.

        Returns
        -------
        npt.NDArray[np.float64]
            One sum for each margin.

        """
        sizes = np.diff(np.append(self.starts, len(reduced)))
        groups = np.repeat(np.arange(len(sizes)), sizes)
        ties = np.flatnonzero((reduced == least[groups]) & (reduced < 0))
        _, first = np.unique(groups[ties], return_index=True)
        total: npt.NDArray[np.float64] = self.gains[ties[first]].sum(axis=0)
        return total


@attrs.frozen
class MarginPrices:
    """A lower bound on the cost of each set, and how much the bound rises when a set must pick an alternative.

    Attributes
    ----------
    lower_bound: float
        No set of the problem costs less.
    excess: npt.NDArray[np.float64]
        For each row of ``CoveringProblem.gain_rows``, how far the cost of a set that picks it is above ``lower_bound``
        at least.

    """

    lower_bound: float
    excess: npt.NDArray[np.float64]

    def closest(self, count: int) -> npt.NDArray[np.intp]:
        """Find the alternatives that raise the bound the least.

        Parameters
        ----------
        count: int
            The most alternatives.

        Returns
        -------
        npt.NDArray[np.intp]
            The rows, in order.

        """
        return np.sort(np.argsort(self.excess, kind="stable")[:count])

    def within(self, cost: float) -> npt.NDArray[np.intp]:
        """Find the alternatives that a set of at most a cost can pick.

        Parameters
        ----------
        cost: float
            The cost of a known set.

        Returns
        -------
        npt.NDArray[np.intp]
            The rows, in order. Every other alternative makes a set dearer than the known one.

        """
        return np.flatnonzero(self.lower_bound + self.excess <= cost + _COST_TOLERANCE * max(1.0, cost))


def _search_prices(rows: _Rows, needs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Raise the lower bound with subgradient steps.

    Returns
    -------
    npt.NDArray[np.float64]
        The prices with the best bound found, one for each margin.

    """
    prices = np.zeros(len(needs))
    best_prices, best_bound = prices, 0.0
    step, waited = 1.0, 0
    for _ in range(_MOST_STEPS):
        reduced = rows.reduced(prices)
        least = rows.least(reduced)
        bound = float(needs @ prices + least.sum())
        if bound > best_bound + _LEAST_PROGRESS * abs(best_bound):
            best_prices, best_bound, waited = prices, bound, 0
        else:
            waited += 1
        if waited == _PATIENCE:
            step, waited, prices = step / 2, 0, best_prices
            if step < _LEAST_STEP:
                break
            continue
        # a margin that the cheapest picks miss gets a higher price, and one that they pass gets a lower one
        missing = needs - rows.picked_gains(reduced, least)
        distance = float(missing @ missing)
        # the picks reach each margin with nothing to spare, so the bound is their cost and cannot rise
        if distance < _LEAST_DISTANCE:
            break
        length = step * max(abs(bound), rows.costs.min()) / distance
        prices = np.maximum(prices + length * missing, 0.0)
    return best_prices


def margin_prices(problem: CoveringProblem, *, epsilon: float) -> MarginPrices:
    """Find a price for each margin that gives a high lower bound on the cost of a set.

    Parameters
    ----------
    problem: CoveringProblem
        The problem, with at least one alternative. Without costs, each alternative costs 1.
    epsilon: float
        The least value that the solver asks of each scaled margin (``build_model``).

    Returns
    -------
    MarginPrices
        The bound, and the excess of each alternative.

    Examples
    --------
    Each group reaches one margin, so a set needs both, and the dear alternative of the first group costs 7 more:

    >>> problem = CoveringProblem([-1.0, -1.0], [[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0]]], costs=[[2.0, 9.0], [3.0]])
    >>> prices = margin_prices(problem, epsilon=0.0)
    >>> prices.within(5.0).tolist()
    [0, 2]

    """
    scales = np.array(problem.scales)
    sizes = [len(alternatives) for alternatives in problem.groups]
    starts = [start for start, size in zip(itertools.accumulate(sizes, initial=0), sizes, strict=False) if size]
    rows = _Rows(problem.gain_rows / scales, problem.cost_rows, np.array(starts, dtype=np.intp))
    needs = epsilon - np.array(problem.worst) / scales
    prices = _search_prices(rows, needs)
    reduced = rows.reduced(prices)
    least = rows.least(reduced)
    group_sizes = np.diff(np.append(rows.starts, len(reduced)))
    return MarginPrices(float(needs @ prices + least.sum()), reduced - np.repeat(least, group_sizes))
