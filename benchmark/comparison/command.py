"""Compare EBaMl with the projects that its documentation names, on real datasets.

Usage: ``uv run --group comparison python benchmark/run.py comparison [SUITE ...] [--workers N] [--no-progress]``.
Each suite writes ``benchmark/comparison/results/<suite>.json``, which the reports in ``benchmark/comparison/reports/``
read. The suites ``descriptions``, ``advice``, ``conversation`` and ``computed_facts_rehearsal`` send real requests. A
run that costs money needs ``--plan``.
"""

import functools
import importlib
import os
import types
from collections.abc import Callable, Collection, Mapping
from typing import Annotated, Literal

import attrs
import cyclopts
import msgspec

from benchmark.comparison.authorization import Budget, Permission, merged_seen, permit
from benchmark.comparison.cases import add_seen, read_seen
from benchmark.comparison.confirmation import Confirmation, confirm
from benchmark.comparison.evidence import Evidence, read_replies, replies_path
from benchmark.comparison.jobs import RAW_DIR, RESULTS_DIR, write_results
from benchmark.comparison.plans import PLANS_DIR, Plan, read_plan
from benchmark.comparison.provenance import SOURCES, check_sdk, installed_prompts
from benchmark.comparison.runs import fail, finish, read_log, start

type Suite = Literal[
    "recourse",
    "model_kinds",
    "reasons",
    "editing",
    "graph_texts",
    "descriptions",
    "advice",
    "conversation",
    "computed_facts_rehearsal",
]
# the suites that send no request, and that run without a suite on the command line
OFFLINE_SUITES: tuple[Suite, ...] = ("recourse", "model_kinds", "reasons", "editing", "graph_texts")
# the module of each suite, with a function run(workers, progress)
MODULES: Mapping[Suite, str] = {
    "recourse": "benchmark.comparison.recourse",
    "model_kinds": "benchmark.comparison.model_kinds",
    "reasons": "benchmark.comparison.reasons",
    "editing": "benchmark.comparison.editing",
    "graph_texts": "benchmark.comparison.graph_texts",
    "descriptions": "benchmark.comparison.descriptions",
    "advice": "benchmark.comparison.advice",
    "conversation": "benchmark.comparison.conversation",
    "computed_facts_rehearsal": "benchmark.comparison.computed_facts",
}


# The suites that run a plan, with a function collect(plan, seen, workers, progress) that gives one Outcome for each
# case and method. The command tests the outcomes, so a suite cannot choose the test.
PLAN_SUITES: Mapping[str, str] = {"computed_facts": "benchmark.comparison.computed_facts"}


# next to the saved replies, because an attempt that finds the replies must also find what they cost
BUDGETS_DIR = RAW_DIR / "budgets"


def _client() -> types.ModuleType:
    # chat_client imports ebaml, which the suites with no LLM do not need for this
    return importlib.import_module("benchmark.comparison.chat_client")


def _logged(suite: str, make: Callable[[], None], permission: Permission) -> None:
    """Run a suite with an LLM, and log its start and its end, also when it fails."""
    evidence = Evidence()
    _client().begin_run(evidence, permission)
    started = start(RESULTS_DIR, suite, plan=permission.name, plan_digest=permission.digest)
    try:
        make()
    except BaseException as error:
        # an error or Ctrl+C after some replies is a run too
        fail(RESULTS_DIR, started, error)
        raise
    finally:
        add_seen(RESULTS_DIR, evidence.cases)
    finish(RESULTS_DIR, started, evidence.served, evidence.tokens)


def _confirm(plan: Plan, seen: Collection[str], *, workers: int, progress: bool) -> None:
    # nosemgrep: non-literal-import -- the name comes from the fixed table PLAN_SUITES
    module = importlib.import_module(PLAN_SUITES[plan.suite])
    found = confirm(plan, module.collect(plan, seen, workers=workers, progress=progress))
    write_results(plan.suite, found, replies=_client().run_replies())


def _replay_plan(name: str, *, workers: int, progress: bool) -> None:
    """Make the result of a plan again from its saved replies."""
    plan = read_plan(PLANS_DIR / f"{name}.yml")
    committed = msgspec.json.decode((RESULTS_DIR / f"{plan.suite}.json").read_bytes(), type=Confirmation)
    # the run itself put its cases on the list, and at its start they were not there
    seen = read_seen(RESULTS_DIR) - {outcome.case for outcome in committed.outcomes}
    _client().begin_run(Evidence(source=read_replies(replies_path(RESULTS_DIR, plan.suite)), replay=True))
    _confirm(plan, seen, workers=workers, progress=progress)


def _run_plan(name: str, *, workers: int, progress: bool) -> None:
    path = PLANS_DIR / f"{name}.yml"
    plan = read_plan(path)
    permission = permit(path, plan, list(PLAN_SUITES), read_log(RESULTS_DIR))
    budget = Budget(os.environ["OPENROUTER_API_KEY"], plan.most_dollars, BUDGETS_DIR / f"{name}.json")
    budget.check()
    make = functools.partial(_confirm, plan, merged_seen(), workers=workers, progress=progress)
    _logged(plan.suite, make, attrs.evolve(permission, budget=budget))


app: cyclopts.App = cyclopts.App(name="comparison", help=__doc__.splitlines()[0], result_action="return_value")


@app.default
def run(
    *suites: Annotated[Suite, cyclopts.Parameter(show_choices=True)],
    workers: int = 4,
    progress: bool = True,
    replay: Annotated[bool, cyclopts.Parameter(negative="")] = False,
    plan: str = "",
) -> int:
    """Run the suites, and write their results.

    Parameters
    ----------
    suites: Suite
        The suites to run. The default runs every suite that sends no request to an LLM.
    workers: int
        The number of processes, or of threads for a suite that waits for an LLM.
    progress: bool
        Show a progress bar on the error stream. Use ``--no-progress`` to turn it off.
    replay: bool
        Make the result of a suite or of a plan again from its saved replies, and send no request.
    plan: str
        The name of a plan of ``benchmark/comparison/plans/``, for a run that costs money. The plan names its suite.

    Returns
    -------
    int
        The exit code, 0.

    Raises
    ------
    ValueError
        If ``plan`` comes with a suite.

    """
    if plan and suites:
        msg = "a plan names its suite, so give --plan with no suite"
        raise ValueError(msg)
    if not replay and (plan or SOURCES.keys() & set(suites)):
        check_sdk(installed_prompts())
    if plan:
        (_replay_plan if replay else _run_plan)(plan, workers=workers, progress=progress)
        return 0
    for suite in suites or OFFLINE_SUITES:
        # a suite imports the methods that it compares, which only the group comparison installs
        # nosemgrep: non-literal-import -- the name comes from the fixed table MODULES
        module = importlib.import_module(MODULES[suite])
        make = functools.partial(module.run, workers=workers, progress=progress)
        if suite not in SOURCES:
            # the suites with no LLM have fixed seeds, so a second run proves them and they need no log
            make()
        elif replay:
            evidence = Evidence(source=read_replies(replies_path(RESULTS_DIR, suite)), replay=True)
            _client().begin_run(evidence)
            make()
            add_seen(RESULTS_DIR, evidence.cases)
        else:
            _logged(suite, make, Permission())
    return 0
