"""Run the jobs of a suite in processes, and write the results that the reports read."""

import contextlib
import io
import multiprocessing
import os
import signal
import sys
import time
import types
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import attrs
import msgspec
import numpy as np
import numpy.typing as npt
import progressbar

from benchmark.comparison.tables import SEED

RESULTS_DIR = Path(__file__).resolve().parent / "results"
# the suites whose result is missing or old
PENDING_FILE = "pending.json"
RAW_DIR = Path(__file__).resolve().parent / ".raw"
RESAMPLES = 2000
CONFIDENCE = 0.95
_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


@attrs.frozen
class Estimate:
    """A mean over people or tasks, with its bootstrap interval."""

    mean: float
    low: float
    high: float
    count: int


def estimate(values: Sequence[float]) -> Estimate | None:
    """Compute a mean and its percentile bootstrap interval.

    Parameters
    ----------
    values: Sequence[float]
        One value for each person or task.

    Returns
    -------
    Estimate | None
        The mean with the interval of ``CONFIDENCE``, or ``None`` without values.

    """
    if not values:
        return None
    sample: npt.NDArray[np.float64] = np.asarray(values, dtype=float)
    positions = np.random.default_rng(SEED).integers(0, len(sample), (RESAMPLES, len(sample)))
    tail = (1 - CONFIDENCE) / 2
    low, high = np.quantile(sample[positions].mean(axis=1), [tail, 1 - tail]).tolist()
    return Estimate(float(sample.mean()), low, high, len(sample))


@attrs.frozen
class Attempt[Result]:
    """What a call of a compared method gave.

    Attributes
    ----------
    result: Result | None
        The result, or ``None`` after an exception.
    error: str
        The name of the exception, or an empty text.
    detail: str
        The message of the exception.
    seconds: float
        The time of the call.

    """

    result: Result | None
    error: str
    detail: str
    seconds: float


class TimeLimitError(Exception):
    """A compared method reached the time limit of a call."""


@contextlib.contextmanager
def _time_limit(seconds: float | None) -> Generator[None]:
    """Stop the body with a ``TimeLimitError`` after some seconds.

    The signal needs the main thread, and each job has a process of its own.
    """
    if seconds is None:
        yield
        return

    def stop(_signal: int, _frame: types.FrameType | None) -> None:
        raise TimeLimitError

    earlier = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, earlier)


def attempt[Result](function: Callable[[], Result], *, limit_seconds: float | None = None) -> Attempt[Result]:
    """Call a compared method, and keep its failure as a result.

    Parameters
    ----------
    function: Callable[[], Result]
        The call. Its output to the console is dropped, because the methods and their solvers write there.
    limit_seconds: float, optional
        The time limit. A call that reaches it is a failure with the name ``TimeLimitError``. The default has no limit.

    Returns
    -------
    Attempt[Result]
        The result or the exception, and the time.

    """
    start = time.perf_counter()
    try:
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
            _time_limit(limit_seconds),
        ):
            result = function()
    except Exception as failure:  # ruff: ignore[catch-exception-or-base-exception] -- any error of a compared method is a result to count
        return Attempt(None, type(failure).__name__, str(failure), time.perf_counter() - start)
    return Attempt(result, "", "", time.perf_counter() - start)


def run_jobs[Job, Result](
    function: Callable[[Job], Result],
    jobs: Sequence[Job],
    *,
    workers: int,
    progress: bool = True,
) -> list[Result]:
    """Run a function on each job in a pool of processes.

    Parameters
    ----------
    function: Callable[[Job], Result]
        A module-level function.
    jobs: Sequence[Job]
        The jobs.
    workers: int
        The number of processes.
    progress: bool
        Whether to show a progress bar on the error stream.

    Returns
    -------
    list[Result]
        The results in the order of the jobs.

    """
    if not jobs:
        return []
    # one thread for each process, so that the processes do not compete and the times stay comparable
    os.environ.update(dict.fromkeys(_THREADS, "1"))
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        return _collect([pool.submit(function, job) for job in jobs], progress=progress)


def run_threads[Job, Result](
    function: Callable[[Job], Result],
    jobs: Sequence[Job],
    *,
    threads: int,
    progress: bool = True,
) -> list[Result]:
    """Run a function that waits for an LLM on each job in a pool of threads.

    Parameters
    ----------
    function: Callable[[Job], Result]
        The function.
    jobs: Sequence[Job]
        The jobs.
    threads: int
        The number of threads.
    progress: bool
        Whether to show a progress bar on the error stream.

    Returns
    -------
    list[Result]
        The results in the order of the jobs.

    """
    with ThreadPoolExecutor(threads) as pool:
        return _collect([pool.submit(function, job) for job in jobs], progress=progress)


def _collect[Result](futures: Sequence[Future[Result]], *, progress: bool) -> list[Result]:
    """Wait for the futures, and count them on a progress bar.

    Returns
    -------
    list[Result]
        The results in the order of the futures.

    """
    bar = progressbar.ProgressBar(max_value=len(futures), fd=sys.stderr) if progress else contextlib.nullcontext()
    with bar as shown:
        for future in as_completed(futures):
            future.result()
            if shown is not None:
                shown.increment(force=True)
    return [future.result() for future in futures]


# nosemgrep: ebaml-no-object-type -- each suite writes its own attrs class
@attrs.frozen
class Pending:
    """Why the results of a suite are work in progress.

    Attributes
    ----------
    title: str
        The name of the result that a reader of the documentation sees.
    measured: bool
        Whether a results file exists. It is false for a suite with no result, and true for results that a change of
        EBaMl made old.
    reason: str
        What the result does not cover yet, in full sentences for a user of EBaMl. The reports and the documentation
        show it.

    """

    title: str
    measured: bool
    reason: str


def read_pending(directory: Path | None = None) -> dict[str, Pending]:
    """Read which suites are work in progress.

    Parameters
    ----------
    directory: Path | None
        The directory of the results. The default is the one of this benchmark.

    Returns
    -------
    dict[str, Pending]
        The reason for each such suite.

    """
    return msgspec.json.decode(((directory or RESULTS_DIR) / PENDING_FILE).read_bytes(), type=dict[str, Pending])


def _finish(suite: str) -> None:
    """Remove a suite from the work in progress, because it has a new result."""
    if not (RESULTS_DIR / PENDING_FILE).exists():
        return
    pending = {name: entry for name, entry in read_pending().items() if name != suite}
    text = msgspec.json.format(msgspec.json.encode(pending), indent=1)
    (RESULTS_DIR / PENDING_FILE).write_bytes(text + b"\n")


def write_results(suite: str, results: object, *, raw: object | None = None) -> Path:
    """Write the summary of a suite, which git tracks, and its raw answers, which git ignores.

    A suite with a new result is no longer work in progress, so its entry leaves ``pending.json``. The reports and the
    documentation then drop their note.

    Parameters
    ----------
    suite: str
        The name of the suite.
    results: object
        The summary, as attrs classes, lists and mappings.
    raw: object | None
        The answers behind the summary.

    Returns
    -------
    Path
        The file of the summary.

    """
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{suite}.json"
    path.write_bytes(msgspec.json.format(msgspec.json.encode(_rounded(msgspec.to_builtins(results))), indent=1) + b"\n")
    if raw is not None:
        RAW_DIR.mkdir(exist_ok=True)
        (RAW_DIR / f"{suite}.json").write_bytes(msgspec.json.encode(raw))
    _finish(suite)
    return path


type _Plain = float | str | list[_Plain] | dict[str, _Plain] | None


def _rounded(value: _Plain) -> _Plain:
    """Round each number to 5 digits after the point, so that a rerun gives a readable diff.

    Returns
    -------
    _Plain
        The value with rounded numbers.

    """
    match value:
        case float():
            return round(value, 5)
        case list():
            return [_rounded(item) for item in value]
        case dict():
            return {key: _rounded(item) for key, item in value.items()}
        case _:
            return value
