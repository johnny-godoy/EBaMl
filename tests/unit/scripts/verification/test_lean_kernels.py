"""Tests of the check of the Lean proofs with independent kernels."""

import os
from collections.abc import Callable, Sequence
from pathlib import Path

import attrs
import pytest
from scripts.fixed_command import CommandResult
from scripts.verification import lean_kernels
from scripts.verification.lean_kernels import MODULE_DIRECTORIES

EXPORT = """\
{"in":1,"str":{"pre":0,"str":"bound"}}
{"ie":0,"sort":0}
{"thm":{"levelParams":[],"name":1,"type":0,"value":0}}
"""
ACCEPTED = CommandResult(0, "accepted", "")
REJECTED = CommandResult(1, "", "Lean default kernel rejected the solution")


@attrs.define
class FakeLean:
    """The commands of Lean, with the answers that a test sets."""

    names: str = "bound\n"
    proofs: CommandResult = ACCEPTED
    bypass: CommandResult = REJECTED
    compiled: CommandResult = ACCEPTED
    commands: list[list[str]] = attrs.field(factory=list)

    def run(
        self,
        argv: Sequence[str | os.PathLike[str]],
        *,
        cwd: str | os.PathLike[str] | None = None,
        capture_output: bool = True,
    ) -> CommandResult:
        """Answer one command.

        Returns
        -------
        CommandResult
            The answer.

        """
        words = [os.fspath(word) for word in argv]
        assert cwd == lean_kernels.PROOFS
        self.commands.append(words)
        if "check" in words:
            return self.bypass if capture_output else self.proofs
        if "leanexport" in words:
            return CommandResult(0, EXPORT, "")
        return CommandResult(0, self.names, "") if "--run" in words else self.compiled


@pytest.fixture
def lean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeLean:
    """Build a project with one theorem and a lock file that fits it.

    Returns
    -------
    FakeLean
        The commands that the script calls.

    """
    fake = FakeLean()
    for directory in MODULE_DIRECTORIES:
        (tmp_path / directory).mkdir(parents=True)
    topic = tmp_path / "EBaMlProofs" / "Topic"
    topic.mkdir(parents=True)
    (topic / "Axioms.lean").write_text("#print axioms bound\n", encoding="utf-8")
    monkeypatch.setattr(lean_kernels, "PROOFS", tmp_path)
    monkeypatch.setattr(lean_kernels, "run_fixed", fake.run)
    assert lean_kernels.main(["--update-lock"]) == 0
    fake.commands.clear()
    return fake


def test_proofs_that_each_kernel_accepts_pass(lean: FakeLean) -> None:
    assert lean_kernels.main([]) == 0
    assert [words for words in lean.commands if "check" in words and "--paranoid" not in words] == []


def test_the_export_holds_each_constant_of_the_repository(lean: FakeLean) -> None:
    lean_kernels.main([])

    assert ["lake", "env", "leanexport", "EBaMlProofs", "--", "bound"] in lean.commands


def test_an_update_of_the_lock_runs_no_kernel(lean: FakeLean) -> None:
    lean_kernels.main(["--update-lock"])

    assert not any("check" in words for words in lean.commands)


def reject_the_proofs(lean: FakeLean) -> None:
    """Let a kernel reject the proofs."""
    lean.proofs = CommandResult(1, "", "")


def accept_the_bypass(lean: FakeLean) -> None:
    """Let the kernels accept the false theorem."""
    lean.bypass = ACCEPTED


def break_the_sandbox(lean: FakeLean) -> None:
    """Let the check of the false theorem end before a kernel runs."""
    lean.bypass = CommandResult(1, "", "bwrap: No such file or directory")


def drop_a_constant(lean: FakeLean) -> None:
    """Let the export miss a constant of the repository."""
    lean.names = "bound\nhidden\n"


def break_the_compiler(lean: FakeLean) -> None:
    """Let Lean fail on the false theorem."""
    lean.compiled = CommandResult(1, "", "unknown option")


def change_the_lock(_lean: FakeLean) -> None:
    """Let the lock hold another digest."""
    (lean_kernels.PROOFS / "statements.lock").write_text("00 library\n00 bound\n", encoding="utf-8")


def remove_the_lock(_lean: FakeLean) -> None:
    """Remove the lock file."""
    (lean_kernels.PROOFS / "statements.lock").unlink()


def remove_the_build(_lean: FakeLean) -> None:
    """Remove the compiled modules of the kernels."""
    (lean_kernels.PROOFS / MODULE_DIRECTORIES[-1]).rmdir()


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (reject_the_proofs, "a kernel did not accept the proofs"),
        (accept_the_bypass, "no kernel rejected the false theorem"),
        (break_the_sandbox, "no kernel rejected the false theorem"),
        (drop_a_constant, "hidden: not in the export"),
        (break_the_compiler, "unknown option"),
        (change_the_lock, "bound: the meaning changed"),
        (remove_the_lock, "bound: not in the lock"),
        (remove_the_build, "run `lake build` in proofs/ first"),
    ],
)
def test_each_damage_fails_the_check(
    lean: FakeLean,
    capsys: pytest.CaptureFixture[str],
    damage: Callable[[FakeLean], None],
    message: str,
) -> None:
    damage(lean)

    assert lean_kernels.main([]) == 1
    assert message in capsys.readouterr().err


def test_the_false_theorem_of_the_repository_turns_the_kernel_off() -> None:
    """A change of the file that leaves a normal proof would make the negative test useless."""
    source = (Path(__file__).resolve().parents[4] / "proofs" / lean_kernels.BYPASS).read_text(encoding="utf-8")

    assert "set_option debug.skipKernelTC true" in source
    assert f"theorem {lean_kernels.BYPASS_THEOREM} : 2 + 2 = 5" in source
