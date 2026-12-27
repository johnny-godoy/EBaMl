"""Tests for the check of the age and the content of each comparison result."""

from pathlib import Path

import attrs
import msgspec
import pytest
from benchmark.comparison import provenance
from benchmark.comparison.evidence import replies_path, write_replies
from benchmark.comparison.jobs import PENDING_FILE, Pending
from benchmark.comparison.provenance import PROVENANCE_FILE, Provenance
from scripts.evidence import results

LOCKED = {"interpret-core": "0.7.0"}


def save(directory: Path, made: dict[str, Provenance]) -> None:
    (directory / PROVENANCE_FILE).write_bytes(msgspec.json.encode(made))


@pytest.fixture
def current(tmp_path: Path) -> Provenance:
    """Write a current result of the suite ``advice``.

    Returns
    -------
    Provenance
        Its record.

    """
    path = tmp_path / "advice.json"
    path.write_bytes(b"[]")
    replies = replies_path(tmp_path, "advice")
    write_replies(replies, {"words": "text"})
    made = Provenance(
        "abc",
        "2026-12-27",
        dict(LOCKED),
        provenance.source_fingerprint("advice"),
        provenance.file_digest(path),
        provenance.file_digest(replies),
    )
    save(tmp_path, {"advice": made})
    (tmp_path / PENDING_FILE).write_bytes(b"{}")
    return made


@pytest.mark.usefixtures("current")
def test_a_current_result_passes(tmp_path: Path) -> None:
    assert results.result_problems(tmp_path, LOCKED) == []


@pytest.mark.usefixtures("current")
def test_an_edited_result_fails_even_if_it_is_pending(tmp_path: Path) -> None:
    (tmp_path / "advice.json").write_bytes(b"[1]")
    waiting = {"advice": Pending(title="Advice", measured=True, reason="A prompt changed.")}
    (tmp_path / PENDING_FILE).write_bytes(msgspec.json.encode(waiting))
    (problem,) = results.result_problems(tmp_path, LOCKED)
    assert "Do not edit a result" in problem


@pytest.mark.parametrize(
    ("sources", "packages", "message"),
    [
        ("old", LOCKED, "a prompt or the code"),
        (provenance.source_fingerprint("advice"), {"interpret-core": "0.6.0"}, "uv.lock has 0.7.0"),
    ],
)
def test_an_old_result_fails_until_it_is_pending(
    tmp_path: Path,
    current: Provenance,
    sources: str,
    packages: dict[str, str],
    message: str,
) -> None:
    save(tmp_path, {"advice": attrs.evolve(current, sources=sources, packages=packages)})
    (problem,) = results.result_problems(tmp_path, LOCKED)
    assert message in problem
    waiting = {"advice": Pending(title="Advice", measured=True, reason="A prompt changed.")}
    (tmp_path / PENDING_FILE).write_bytes(msgspec.json.encode(waiting))
    assert results.result_problems(tmp_path, LOCKED) == []


def test_a_result_needs_a_record_and_a_record_needs_a_result(tmp_path: Path, current: Provenance) -> None:
    save(tmp_path, {"gone": current})
    without_record, without_result = results.result_problems(tmp_path, LOCKED)
    assert "advice: provenance.json has no record" in without_record
    assert "gone: provenance.json has a record" in without_result


@pytest.mark.usefixtures("current")
def test_an_edited_reply_fails(tmp_path: Path) -> None:
    write_replies(replies_path(tmp_path, "advice"), {"words": "a better text"})
    (problem,) = results.result_problems(tmp_path, LOCKED)
    assert "the replies of its run are missing or edited" in problem


def test_the_versions_come_from_the_lock_file() -> None:
    assert results.locked_versions('[[package]]\nname = "pulp"\nversion = "2.9.0"\n') == {"pulp": "2.9.0"}


def test_the_command_fails_on_a_problem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / PENDING_FILE).write_bytes(b"{}")
    monkeypatch.setattr(results, "RESULTS_DIR", tmp_path)
    assert results.main() == 0
    (tmp_path / "advice.json").write_bytes(b"[]")
    assert results.main() == 1
