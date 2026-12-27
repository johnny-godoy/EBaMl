"""Compare EBaMl with the projects that its documentation names, on real datasets.

Usage: ``uv run --group comparison python benchmark/run.py comparison [SUITE ...] [--workers N] [--no-progress]``.
Each suite writes ``benchmark/comparison/results/<suite>.json``, which the reports in ``benchmark/comparison/reports/``
read. The suites ``descriptions``, ``advice`` and ``conversation`` send real requests to free models.
"""

import importlib
from collections.abc import Mapping
from typing import Annotated, Literal

import cyclopts

from benchmark.comparison.evidence import Evidence, read_replies, replies_path
from benchmark.comparison.jobs import RESULTS_DIR
from benchmark.comparison.provenance import SOURCES, check_sdk, installed_prompts

type Suite = Literal[
    "recourse",
    "model_kinds",
    "reasons",
    "editing",
    "graph_texts",
    "fit_quality",
    "descriptions",
    "advice",
    "conversation",
]
# the suites that send no request, and that run without a suite on the command line
OFFLINE_SUITES: tuple[Suite, ...] = ("recourse", "model_kinds", "reasons", "editing", "graph_texts", "fit_quality")
# the module of each suite, with a function run(workers, progress)
MODULES: Mapping[Suite, str] = {
    "recourse": "benchmark.comparison.recourse",
    "model_kinds": "benchmark.comparison.model_kinds",
    "reasons": "benchmark.comparison.reasons",
    "editing": "benchmark.comparison.editing",
    "graph_texts": "benchmark.comparison.graph_texts",
    "fit_quality": "benchmark.comparison.fit_quality",
    "descriptions": "benchmark.comparison.descriptions",
    "advice": "benchmark.comparison.advice",
    "conversation": "benchmark.comparison.conversation",
}


def _begin(suite: Suite, *, replay: bool) -> None:
    # chat_client imports ebaml, which the suites with no LLM do not need for this
    client = importlib.import_module("benchmark.comparison.chat_client")
    saved = read_replies(replies_path(RESULTS_DIR, suite)) if replay else {}
    client.begin_run(Evidence(source=saved, replay=replay))


app: cyclopts.App = cyclopts.App(name="comparison", help=__doc__.splitlines()[0], result_action="return_value")


@app.default
def run(
    *suites: Annotated[Suite, cyclopts.Parameter(show_choices=True)],
    workers: int = 4,
    progress: bool = True,
    replay: Annotated[bool, cyclopts.Parameter(negative="")] = False,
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
        Make the result of a suite with an LLM again from its saved replies, and send no request.

    Returns
    -------
    int
        The exit code, 0.

    """
    if SOURCES.keys() & set(suites) and not replay:
        check_sdk(installed_prompts())
    for suite in suites or OFFLINE_SUITES:
        # the suites with no LLM never read the replies
        if suite in SOURCES:
            _begin(suite, replay=replay)
        # a suite imports the methods that it compares, which only the group comparison installs
        # nosemgrep: non-literal-import -- the name comes from the fixed table MODULES
        importlib.import_module(MODULES[suite]).run(workers=workers, progress=progress)
    return 0
