"""Record how each result of the comparison was made, so that a check can tell a current result from an old one.

``write_results`` of ``jobs.py`` adds one record for each result to ``results/provenance.json``. The record holds the
commit, the day, the versions of the compared packages, a fingerprint of the prompts and the code behind a text of an
LLM, and the hash of the result file. ``scripts/evidence/results.py`` compares the records with the repository.

A record is no proof that a run took place, because a person or an agent can write one by hand. The proof is a second
run that gives the same numbers (``scripts/evidence/rerun.py``).
"""

import datetime as dt
import hashlib
import importlib
import importlib.metadata
import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path

import attrs
import msgspec
from scripts.fixed_command import run_fixed

from benchmark.comparison.evidence import replies_path

ROOT = Path(__file__).resolve().parents[2]
PROVENANCE_FILE = "provenance.json"
_BAML = ROOT / "baml_src"
_EBAML = ROOT / "src" / "ebaml"
# what decides the graph texts and the descriptions of EBaMl
GRAPH_SOURCES = (_EBAML / "graphs",)
DESCRIPTION_SOURCES = (_BAML / "talk_to_ebm.baml", *GRAPH_SOURCES)
# The prompts and the code that decide the texts of each suite with an LLM. No check can run these suites again and
# expect equal numbers, so a change of these files makes the result old. The other suites run again in CI.
SOURCES: Mapping[str, Sequence[Path]] = {
    "computed_facts": (_BAML / "local_explanations.baml", _EBAML / "local"),
    "computed_facts_rehearsal": (_BAML / "local_explanations.baml", _EBAML / "local"),
    "advice": (_BAML / "local_explanations.baml", _EBAML / "local"),
    "conversation": (_BAML / "mcp_agent.baml", _EBAML / "mcp", _EBAML / "local"),
    "descriptions": DESCRIPTION_SOURCES,
}
# the package that fits the models of every suite
_MODELS = "interpret-core"
_RECOURSE = (_MODELS, "gamcoach", "pulp", "dice-ml")
_REASONS = (_MODELS, "anchor-exp", "shap", "lime")
# The packages whose version decides the scores of each suite. A new version can change or break a compared method.
PACKAGES: Mapping[str, Sequence[str]] = {
    "recourse": _RECOURSE,
    "model_kinds": _RECOURSE,
    "reasons": _REASONS,
    "reason_example": _REASONS,
    "editing": (_MODELS, "gamchanger"),
    "graph_texts": (_MODELS, "t2ebm", "tiktoken"),
    "descriptions": (_MODELS, "t2ebm"),
    "advice": (_MODELS,),
    "computed_facts": (_MODELS,),
    "computed_facts_rehearsal": (_MODELS,),
    "conversation": (_MODELS,),
}


class StaleSDKError(RuntimeError):
    """The generated ``baml_sdk`` holds other prompts than ``baml_src``, so a run would measure the wrong prompts."""


@attrs.frozen
class Provenance:
    """How a result was made.

    Attributes
    ----------
    commit: str
        The commit that was checked out during the run.
    day: str
        The day of the run in UTC, as ``YYYY-MM-DD``.
    packages: dict[str, str]
        The installed version of each package of ``PACKAGES``.
    sources: str
        The fingerprint of ``SOURCES``, or an empty text for a suite with no LLM.
    digest: str
        The SHA-256 of the result file.
    replies: str
        The SHA-256 of the file with the replies, or an empty text for a suite with no LLM.

    """

    commit: str
    day: str
    packages: dict[str, str]
    sources: str
    digest: str
    replies: str = ""


def fingerprint(sources: Sequence[Path]) -> str:
    """Name the current version of the code that makes a text.

    Parameters
    ----------
    sources: Sequence[Path]
        The files, and the directories whose Python and BAML files count.

    Returns
    -------
    str
        A short hash of the files.

    """
    files = itertools.chain.from_iterable(
        [source] if source.is_file() else sorted(source.rglob("*.py")) + sorted(source.rglob("*.baml"))
        for source in sources
    )
    return hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()[:12]


def check_sdk(embedded: Mapping[str, str], sources: Path = _BAML) -> None:
    """Stop a suite with an LLM if it would send other prompts than those of the repository.

    ``baml_sdk`` is generated and stays out of git, so it can come from an older ``baml_src``. The fingerprint reads
    ``baml_src``, so the record of such a run would name prompts that the LLM never saw.

    Parameters
    ----------
    embedded: Mapping[str, str]
        The BAML files that ``baml_sdk`` holds.
    sources: Path
        The directory of the BAML files.

    Raises
    ------
    StaleSDKError
        If a file differs or is missing.

    """
    current = {
        path.relative_to(sources).as_posix(): path.read_text(encoding="utf-8") for path in sources.rglob("*.baml")
    }
    if current != dict(embedded):
        msg = "baml_sdk does not match baml_src. Run `baml generate`, and delete the replies in .raw/replies."
        raise StaleSDKError(msg)


def installed_prompts() -> dict[str, str]:
    """Read the BAML files that the installed ``baml_sdk`` holds.

    Returns
    -------
    dict[str, str]
        The text of each file by its path.

    """
    files: dict[str, str] = importlib.import_module("baml_sdk._baml_sources").FILES
    return files


def source_fingerprint(suite: str) -> str:
    """Name the current version of the sources of a suite.

    Parameters
    ----------
    suite: str
        The name of the suite.

    Returns
    -------
    str
        The fingerprint, or an empty text for a suite with no LLM.

    """
    return fingerprint(SOURCES[suite]) if suite in SOURCES else ""


def file_digest(path: Path) -> str:
    """Hash a result file.

    Parameters
    ----------
    path: Path
        The file.

    Returns
    -------
    str
        The SHA-256 of its bytes.

    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_provenance(directory: Path) -> dict[str, Provenance]:
    """Read the record of each result.

    Parameters
    ----------
    directory: Path
        The directory of the results.

    Returns
    -------
    dict[str, Provenance]
        The records by the name of the result. It is empty if there is no file.

    """
    path = directory / PROVENANCE_FILE
    return msgspec.json.decode(path.read_bytes(), type=dict[str, Provenance]) if path.exists() else {}


def record(result: Path) -> None:
    """Record how a result was made, just after its run.

    Parameters
    ----------
    result: Path
        The result file. Its name is the name of the suite.

    """
    suite = result.stem
    replies = replies_path(result.parent, suite)
    made = Provenance(
        commit=run_fixed(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True).stdout.strip(),
        day=dt.datetime.now(dt.UTC).date().isoformat(),
        packages={name: importlib.metadata.version(name) for name in PACKAGES.get(suite, ())},
        sources=source_fingerprint(suite),
        digest=file_digest(result),
        replies=file_digest(replies) if suite in SOURCES and replies.exists() else "",
    )
    records = read_provenance(result.parent)
    before = records.get(suite)
    if before is not None and made.replies and made.replies == before.replies:
        # Equal replies come from a replay, which is no new run. The texts keep the prompts and the packages of their
        # run, or a replay after a change of a prompt would make an old result look current.
        made = attrs.evolve(before, digest=made.digest)
    records[suite] = made
    text = msgspec.json.format(msgspec.json.encode(dict(sorted(records.items()))), indent=1)
    (result.parent / PROVENANCE_FILE).write_bytes(text + b"\n")
