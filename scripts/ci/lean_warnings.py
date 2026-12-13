"""Check the log of `lake build` for a warning or an error in a Lean file of this repository.

`lake build` exits 0 when a file gives a warning, so a linter of `lakefile.toml` only prints its message. This check
makes each warning fail the job `lake build` of `proofs.yml`, as `ruff check` fails on a Python finding. The files of
`vendor/` belong to other projects and must stay byte-identical to them, and Lake downloads the packages of
`.lake/`, so their warnings do not count.

The workflow runs it with the bare `python3` of the runner, which has no project environment, so the module imports
the standard library only. Run it from the repo root: `python3 -m scripts.ci.lean_warnings <log>`.
"""

import re
import sys
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

# Lake prints `warning: <path>:<line>:<column>: <message>`, or `warning: <path>: <message>` for a whole file.
_FINDING = re.compile(r"^(?P<level>warning|error): (?:\./)*(?P<path>[^\s:]+\.lean)\b")
# The directories of other projects: the vendored files and the packages that Lake downloads. Lake may print a path
# relative to the package or an absolute one, so the check looks for the directory anywhere in the path.
FOREIGN_PARTS = frozenset({"vendor", ".lake"})


def lean_findings(log: str) -> list[str]:
    """List the warnings and the errors of the log that come from a Lean file of this repository.

    Parameters
    ----------
    log: str
        The output of `lake build`.

    Returns
    -------
    list[str]
        One line of the log for each finding, in log order. The list is empty when the log passes.

    Examples
    --------
    >>> lean_findings("warning: vendor/A.lean:1:0: unused variable")
    []
    >>> lean_findings("warning: EBaMlProofs/B.lean:3:2: unused variable")
    ['warning: EBaMlProofs/B.lean:3:2: unused variable']

    """
    findings = []
    for line in log.splitlines():
        match = _FINDING.match(line)
        if match and not FOREIGN_PARTS.intersection(PurePosixPath(match["path"]).parts):
            findings.append(line)
    return findings


def main(argv: Sequence[str]) -> int:
    """Report each warning of a Lean file of this repository as an error annotation of GitHub Actions.

    Parameters
    ----------
    argv: Sequence[str]
        The path of the log of `lake build`, as the only argument.

    Returns
    -------
    int
        The process exit code: 0 if no Lean file of this repository warns, 1 otherwise.

    """
    (log_path,) = argv
    findings = lean_findings(Path(log_path).read_text(encoding="utf-8"))
    for finding in findings:
        sys.stderr.write(f"::error::{finding}\n")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
