"""Tests for the record of how a result of the comparison was made."""

from pathlib import Path

import pytest
from benchmark.comparison import provenance
from benchmark.comparison.command import MODULES


@pytest.mark.parametrize("name", ["prompt.baml", "code.py"])
def test_a_change_of_a_prompt_or_the_code_changes_the_fingerprint(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_text("old", encoding="utf-8")
    before = provenance.fingerprint([tmp_path])
    path.write_text("new", encoding="utf-8")
    assert provenance.fingerprint([tmp_path]) != before


def test_the_record_names_the_run_and_the_file(tmp_path: Path) -> None:
    result = tmp_path / "advice.json"
    result.write_bytes(b"[]")
    provenance.record(result)
    made = provenance.read_provenance(tmp_path)["advice"]
    assert (made.digest, made.sources) == (provenance.file_digest(result), provenance.source_fingerprint("advice"))
    assert set(made.packages) == set(provenance.PACKAGES["advice"])


def test_a_new_run_keeps_the_records_of_the_other_suites(tmp_path: Path) -> None:
    for suite in ("one", "two"):
        path = tmp_path / f"{suite}.json"
        path.write_bytes(b"[]")
        provenance.record(path)
    assert set(provenance.read_provenance(tmp_path)) == {"one", "two"}


def test_a_replay_keeps_the_record_of_its_run(tmp_path: Path) -> None:
    result = tmp_path / "advice.json"
    result.write_bytes(b"[]")
    provenance.record(result)
    path = tmp_path / provenance.PROVENANCE_FILE
    older = path.read_text().replace(provenance.read_provenance(tmp_path)["advice"].day, "2020-01-01")
    path.write_text(older)
    provenance.record(result)
    assert provenance.read_provenance(tmp_path)["advice"].day == "2020-01-01"


def test_each_suite_names_its_packages() -> None:
    assert set(MODULES) <= set(provenance.PACKAGES)


def test_each_named_source_exists() -> None:
    assert all(path.exists() for sources in provenance.SOURCES.values() for path in sources)


def test_a_run_with_the_prompts_of_an_older_sdk_stops(tmp_path: Path) -> None:
    """A rerun with a stale SDK measured the old prompts, and its record named the current ones."""
    (tmp_path / "chat.baml").write_text("new prompt", encoding="utf-8")
    provenance.check_sdk({"chat.baml": "new prompt"}, tmp_path)
    for embedded in ({"chat.baml": "old prompt"}, {"other.baml": "new prompt"}):
        with pytest.raises(provenance.StaleSDKError, match="baml generate"):
            provenance.check_sdk(embedded, tmp_path)
