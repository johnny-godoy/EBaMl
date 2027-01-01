"""Check the compiled Lean proofs with independent kernels, and compare their statements with the lock file.

``lake build`` and ``#print axioms`` trust the process that ran the proofs. Code in a Lean file can add a constant that
the kernel never checked, and then both accept a false theorem (``proofs/checks/KernelBypass.lean``). This script
trusts neither of them:

1. It exports each constant of this repository that a theorem can use, with all that it depends on, to a text file.
2. It compares the meaning of the main theorems with ``proofs/statements.lock`` (``statement_lock.py``).
3. ``lake check --paranoid`` replays the file in Lean's kernel and in the other kernels that Lean ships, and it fails
   on an axiom other than the three standard ones.
4. It gives ``KernelBypass.lean`` to the same kernels, and it fails unless they reject it.

Run ``lake build`` in ``proofs/`` first. Then run the script from the repo root:
``uv run --only-group lean python -m scripts.verification.lean_kernels``. The kernels need ``bubblewrap``.
"""

import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import attrs
import cyclopts

from scripts.fixed_command import CommandResult, run_fixed
from scripts.verification.lean_export import LeanExport, missing_constants, read_export
from scripts.verification.statement_lock import compare_locks, lock_statements, main_theorems, read_lock, write_lock

PROOFS: Path = Path(__file__).resolve().parents[2] / "proofs"
LIBRARY = "EBaMlProofs"
# the compiled modules of this repository. Aeneas is vendored with no change, so it counts as a library.
MODULE_DIRECTORIES = (
    ".lake/build/lib/lean/EBaMlProofs",
    ".lake/build/lib/lean/FP",
    "kernels/.lake/build/lib/lean/EBaMlKernels",
)
BYPASS = "checks/KernelBypass.lean"
BYPASS_THEOREM = "falseSum"
# the message of `lake check` for Lean's own kernel. Another message is a fault of the check, not a rejected proof.
REJECTION = "Lean default kernel rejected"


class LeanCheckError(Exception):
    """A step before the kernels failed, so the check has no result."""


@attrs.frozen
class LeanProject:
    """The Lake project of the proofs, and the commands that the check runs in it."""

    directory: Path

    def own_constants(self) -> list[str]:
        """List the constants that the compiled modules of this repository define, without the partial and unsafe ones.

        Returns
        -------
        list[str]
            The names, in order.

        Raises
        ------
        LeanCheckError
            If the proofs are not built, or Lean fails.

        """
        missing = [directory for directory in MODULE_DIRECTORIES if not (self.directory / directory).is_dir()]
        if missing:
            msg = f"run `lake build` in proofs/ first: no {', '.join(missing)}"
            raise LeanCheckError(msg)
        listed = self._run("lean", "--run", "checks/ConstantNames.lean", *MODULE_DIRECTORIES)
        return sorted(set(listed.stdout.splitlines()))

    def theorems(self) -> list[str]:
        """List the main theorems.

        Returns
        -------
        list[str]
            The names in the ``Axioms.lean`` files.

        """
        files = sorted((self.directory / LIBRARY).glob("*/Axioms.lean"))
        return main_theorems(path.read_text(encoding="utf-8") for path in files)

    def export(self, module: str, names: Sequence[str], target: Path, search_path: Path | None = None) -> None:
        """Write constants of a module, and all that they depend on, to a file.

        Parameters
        ----------
        module : str
            The module.
        names : Sequence[str]
            The constants.
        target : Path
            The file to write.
        search_path : Path | None
            A directory with a compiled module outside the project, or ``None``.

        """
        prefix = ["env", f"LEAN_PATH={search_path}"] if search_path else []
        written = self._run(*prefix, "leanexport", module, "--", *names)
        target.write_text(written.stdout, encoding="utf-8")

    def compile_bypass(self, directory: Path) -> str:
        """Compile the false theorem. Lean accepts it, which shows why the other kernels are needed.

        Parameters
        ----------
        directory : Path
            The directory for the compiled module.

        Returns
        -------
        str
            The name of the module.

        """
        module = Path(BYPASS).stem
        self._run("lean", BYPASS, "-o", str(directory / f"{module}.olean"))
        return module

    def replay(self, export: Path, *, capture_output: bool) -> CommandResult:
        """Check an export file with each kernel.

        Parameters
        ----------
        export : Path
            The export file.
        capture_output : bool
            Whether to return the output, or to show it as it comes.

        Returns
        -------
        CommandResult
            The result of ``lake check``.

        """
        argv = ["lake", "check", "--paranoid", f"--from-export={export}"]
        return run_fixed(argv, cwd=self.directory, capture_output=capture_output)

    def _run(self, *argv: str) -> CommandResult:
        result = run_fixed(["lake", "env", *argv], cwd=self.directory)
        if result.returncode:
            msg = f"`lake env {' '.join(argv[:3])}` failed:\n{result.stdout[-2000:]}{result.stderr[-2000:]}"
            raise LeanCheckError(msg)
        return result


def lock_problems(export: LeanExport, theorems: Sequence[str], own: Sequence[str], lock: Path) -> list[str]:
    """Compare the meaning of the main theorems with the lock file.

    Parameters
    ----------
    export : LeanExport
        The export of the proofs.
    theorems : Sequence[str]
        The main theorems.
    own : Sequence[str]
        The constants of this repository.
    lock : Path
        The lock file.

    Returns
    -------
    list[str]
        One line for each difference.

    """
    locked = read_lock(lock.read_text(encoding="utf-8")) if lock.is_file() else {}
    return compare_locks(locked, lock_statements(export, theorems, own)).describe()


def bypass_problems(project: LeanProject, directory: Path) -> list[str]:
    """Check that the kernels reject the false theorem.

    Parameters
    ----------
    project : LeanProject
        The proofs.
    directory : Path
        A directory for the files of the test.

    Returns
    -------
    list[str]
        The reason if no kernel rejected it, and an empty list otherwise.

    """
    export = directory / "bypass.ndjson"
    project.export(project.compile_bypass(directory), [BYPASS_THEOREM], export, search_path=directory)
    result = project.replay(export, capture_output=True)
    output = result.stdout + result.stderr
    if result.returncode and REJECTION in output:
        return []
    return [f"no kernel rejected the false theorem of {BYPASS}, so the check proves nothing:\n{output[-2000:]}"]


app: cyclopts.App = cyclopts.App(
    name="lean-kernels",
    help=__doc__.splitlines()[0] if __doc__ else None,
    result_action="return_value",
)


@app.default
def lean_kernels(*, update_lock: bool = False) -> int:
    """Check the proofs with independent kernels, and their statements against the lock file.

    Parameters
    ----------
    update_lock : bool
        Write the lock file from the compiled proofs, and do not run the kernels. Do this only after the maintainer
        approved the changed statements.

    Returns
    -------
    int
        0 if each check passes, 1 otherwise.

    """
    try:
        problems = _check(LeanProject(PROOFS), update_lock=update_lock)
    except LeanCheckError as error:
        problems = [str(error)]
    for problem in problems:
        sys.stderr.write(f"error: {problem}\n")
    return 1 if problems else 0


def _check(project: LeanProject, *, update_lock: bool) -> list[str]:
    own = project.own_constants()
    theorems = project.theorems()
    lock = project.directory / "statements.lock"
    with tempfile.TemporaryDirectory(prefix="ebaml-lean-") as name:
        directory = Path(name)
        file = directory / "proofs.ndjson"
        project.export(LIBRARY, own, file)
        export = read_export(file)
        sys.stdout.write(f"exported {len(own)} constants of EBaMl, {len(export.constants)} in total\n")
        problems = [f"{missing}: not in the export" for missing in missing_constants(export, [*own, *theorems])]
        if problems:
            return problems
        if update_lock:
            lock.write_text(write_lock(lock_statements(export, theorems, own)), encoding="utf-8")
            return []
        problems = lock_problems(export, theorems, own, lock)
        if problems:
            problems.append("the statements differ from proofs/statements.lock. See .claude/rules/proofs.md.")
        sys.stdout.write(f"compared {len(theorems)} theorems with {lock.name}\n")
        sys.stdout.flush()
        if project.replay(file, capture_output=False).returncode:
            problems.append("a kernel did not accept the proofs")
        return [*problems, *bypass_problems(project, directory)]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the check from the command line.

    Parameters
    ----------
    argv : Sequence[str] | None
        The arguments of the command line, without the program name. ``None`` reads ``sys.argv``.

    Returns
    -------
    int
        The exit code of the command.

    """
    return int(app(list(argv) if argv is not None else None))


if __name__ == "__main__":
    sys.exit(main())
