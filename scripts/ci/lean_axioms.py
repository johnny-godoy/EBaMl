"""Check the log of `lake build` for `sorry` and for axioms outside the three standard ones.

`lake build` exits 0 for a theorem that uses `sorry`, so the job `lake build` of `proofs.yml` reads the log. Each
`#print axioms` line of an `Axioms.lean` file names the axioms of one theorem. A theorem may depend on any subset of
`propext`, `Classical.choice` and `Quot.sound`, including none. The check fails when:

- the build did not complete,
- a declaration uses `sorry`,
- the log holds no `#print axioms` output,
- a theorem depends on an axiom outside the three, for example `sorryAx` or a new `axiom`.

The workflow runs it with the bare `python3` of the runner, which has no project environment, so the module imports
the standard library only. Run it from the repo root: `python3 -m scripts.ci.lean_axioms <log>`.
"""

import re
import sys
from collections.abc import Sequence
from pathlib import Path

STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
_DEPENDS = re.compile(r"'(?P<theorem>[^']+)' depends on axioms: \[(?P<axioms>[^\]]*)\]")
_NO_AXIOMS = re.compile(r"'[^']+' does not depend on any axioms")
_SORRY = re.compile(r"declaration uses .sorry.")


def axiom_problems(log: str) -> list[str]:
    """List the problems of the log of `lake build`.

    Parameters
    ----------
    log: str
        The output of `lake build`.

    Returns
    -------
    list[str]
        One message for each problem. The list is empty when the log passes.

    Examples
    --------
    >>> axiom_problems("Build completed successfully. 'A.b' depends on axioms: [propext]")
    []

    """
    if "Build completed successfully" not in log:
        return ["the build did not complete"]
    if _SORRY.search(log):
        return ["a declaration uses sorry"]
    # Lean wraps a long line, so join the log into one line before it is searched.
    joined = " ".join(log.split())
    printed = list(_DEPENDS.finditer(joined))
    if not printed and not _NO_AXIOMS.search(joined):
        return ["Axioms.lean printed no axioms"]
    problems = []
    for match in printed:
        axioms = {name.strip() for name in match["axioms"].split(",") if name.strip()}
        if unexpected := sorted(axioms - STANDARD_AXIOMS):
            problems.append(f"{match['theorem']} depends on {', '.join(unexpected)}")
    return problems


def main(argv: Sequence[str]) -> int:
    """Report each problem of the log of `lake build` as an error annotation of GitHub Actions.

    Parameters
    ----------
    argv: Sequence[str]
        The path of the log, as the only argument.

    Returns
    -------
    int
        The process exit code: 0 if the log passes, 1 otherwise.

    """
    (log_path,) = argv
    problems = axiom_problems(Path(log_path).read_text(encoding="utf-8"))
    for problem in problems:
        sys.stderr.write(f"::error::{problem}\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
