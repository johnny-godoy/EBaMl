"""Helpers of the tests of the graphs: a budget check that answers with a fixed list of statuses."""

import itertools
from typing import Literal

from ebaml.graphs.graph_fitting import BudgetCheck
from ebaml.graphs.token_budget import BudgetStatus

type Status = Literal["ok", "warn", "over"]


def budget(status: Status, tokens: int = 10) -> BudgetStatus:
    return BudgetStatus(estimated_tokens=tokens, status=status)


def checker(*statuses: Status, tokens: int = 10) -> BudgetCheck:
    # the check answers with each status in turn, and with the last one after that
    answers = itertools.chain(statuses, itertools.repeat(statuses[-1]))

    def check(*, text: str, max_tokens: int, overbudget_percent: int) -> BudgetStatus:  # ruff: ignore[unused-function-parameter] -- BudgetCheck takes these by name
        return budget(next(answers), tokens)

    return check
