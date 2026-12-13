"""Tests of the script that runs Nagini on the modules with contracts."""

import os
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from scripts.fixed_command import CommandResult
from scripts.verification import nagini

MODULE = '''"""A module."""


def next_position(position: int) -> int:
    """Doc."""
    # @ Requires(0 <= position)
    # @ Ensures(Implies(
    # @     True, Result() == position + 1))
    return position + 1
'''


def fake_nagini(monkeypatch: pytest.MonkeyPatch, returncode: int, output: str = "") -> list[str]:
    """Replace the run of Nagini with one that returns a fixed result.

    Returns
    -------
    list[str]
        The text of each copy that the fake reads, in the order of the runs.

    """
    texts: list[str] = []

    def run(argv: Sequence[str | os.PathLike[str]], *, cwd: str | os.PathLike[str] | None = None) -> CommandResult:
        assert list(argv[:3]) == [sys.executable, "-m", "nagini_translation.main"]
        assert cwd is not None
        copy = Path(argv[3])
        texts.append(copy.read_text(encoding="utf-8"))
        return CommandResult(returncode=returncode, stdout=output.replace("COPY", str(copy)), stderr="")

    monkeypatch.setattr(nagini, "run_fixed", run)
    return texts


def test_a_module_with_a_contract_line_has_contracts() -> None:
    assert nagini.has_contracts(MODULE)


def test_a_comment_with_an_at_sign_inside_the_text_is_no_contract() -> None:
    assert not nagini.has_contracts("x = 1  # @ Requires(True)\n# see @ Requires\n")


def test_the_expanded_module_keeps_the_line_of_each_statement() -> None:
    lines = nagini.expand_contracts(MODULE).splitlines()
    assert lines[5:9] == [
        "    Requires(0 <= position)",
        "    Ensures(Implies(",
        "        True, Result() == position + 1))",
        "    return position + 1",
    ]


def test_the_expanded_module_imports_the_contracts_after_the_last_line() -> None:
    expanded = nagini.expand_contracts(MODULE.rstrip("\n"))
    assert expanded.endswith(nagini.CONTRACT_IMPORTS)
    assert expanded.count("\n") == MODULE.count("\n") + nagini.CONTRACT_IMPORTS.count("\n")


def test_the_expanded_module_differs_from_the_source_only_in_the_contract_lines() -> None:
    source_lines = MODULE.splitlines()
    expanded_lines = nagini.expand_contracts(MODULE).splitlines()[: len(source_lines)]
    changed = [source for source, expanded in zip(source_lines, expanded_lines, strict=True) if source != expanded]
    assert changed == [line for line in source_lines if line.lstrip().startswith("# @")]


def test_the_modules_with_contracts_are_found_in_sorted_order(tmp_path: Path) -> None:
    (tmp_path / "b.py").write_text(MODULE, encoding="utf-8")
    (tmp_path / "inner").mkdir()
    (tmp_path / "inner" / "a.py").write_text(MODULE, encoding="utf-8")
    (tmp_path / "plain.py").write_text("x = 1\n", encoding="utf-8")
    assert nagini.contract_modules(tmp_path) == [tmp_path / "b.py", tmp_path / "inner" / "a.py"]


def test_the_package_has_a_module_with_contracts() -> None:
    assert nagini.SOURCE / "edit" / "head_positions.py" in nagini.contract_modules(nagini.SOURCE)


def test_a_proof_runs_on_the_expanded_copy_and_names_the_source_in_the_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = nagini.SOURCE / "edit" / "head_positions.py"
    texts = fake_nagini(monkeypatch, returncode=1, output="error in COPY")
    result = nagini.verify_module(path)
    assert texts == [nagini.expand_contracts(path.read_text(encoding="utf-8"))]
    assert result == nagini.ModuleResult(path=path, verified=False, output="error in src/ebaml/edit/head_positions.py")


def test_the_command_passes_when_every_module_is_verified(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_nagini(monkeypatch, returncode=0)
    assert nagini.main([]) == 0
    assert "src/ebaml/edit/head_positions.py: verified" in capsys.readouterr().out


def test_the_command_fails_and_shows_the_output_of_a_failed_proof(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_nagini(monkeypatch, returncode=1, output="Postcondition might not hold.\n")
    assert nagini.main([str(nagini.SOURCE / "edit" / "head_positions.py")]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "src/ebaml/edit/head_positions.py: FAILED",
        "Postcondition might not hold.",
    ]


def test_the_command_fails_when_no_module_has_a_contract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(nagini, "SOURCE", tmp_path)
    assert nagini.main([]) == 1
    assert capsys.readouterr().err == "no module of src/ebaml has a contract line\n"
