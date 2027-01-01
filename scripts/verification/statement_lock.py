"""Lock what the main theorems say, so that a changed statement shows in the diff of a pull request.

The Lean kernel checks that each proof fits its statement. It cannot tell whether the statement says what the papers
say. A proof that fails can be made to pass by a weaker statement, or by a weaker definition under the same statement.
The lock file ``proofs/statements.lock`` shows both. It holds one digest for each main theorem, and one for each
definition of this repository that a statement depends on, directly or through other definitions.

The main theorems are the names of the ``#print axioms`` lines in the ``Axioms.lean`` files. The constants of Lean,
Mathlib and Aeneas share one digest, the line ``library``, because their pins already decide what they mean.
"""

import re
from collections.abc import Collection, Iterable, Mapping

import attrs

from scripts.verification.lean_export import LeanExport, digest_of

LIBRARY = "library"
PRINTED_THEOREM: re.Pattern[str] = re.compile(r"^#print axioms (?P<name>\S+)$", flags=re.MULTILINE)
# the characters of a digest that the lock keeps: 128 bits, which no accident repeats
DIGEST_LENGTH = 32
HEADER = """\
# What the main theorems of proofs/ say: one digest for each theorem statement and for each definition that it uses.
# A changed line changes the meaning of a theorem, so the maintainer reviews it (.claude/rules/proofs.md).
# Written by: uv run --only-group lean python -m scripts.verification.lean_kernels --update-lock
"""


@attrs.frozen
class LockChanges:
    """The names that differ between the lock file and the proofs."""

    added: list[str]
    removed: list[str]
    changed: list[str]

    def describe(self) -> list[str]:
        """Write one line for each difference.

        Returns
        -------
        list[str]
            The lines. The list is empty when the lock file fits the proofs.

        """
        return [
            *(f"{name}: not in the lock" for name in self.added),
            *(f"{name}: in the lock, but no statement uses it" for name in self.removed),
            *(f"{name}: the meaning changed" for name in self.changed),
        ]


def main_theorems(axiom_files: Iterable[str]) -> list[str]:
    """List the theorems that the ``Axioms.lean`` files print.

    Parameters
    ----------
    axiom_files : Iterable[str]
        The text of each file.

    Returns
    -------
    list[str]
        The names of the theorems, in order.

    """
    return sorted({match["name"] for text in axiom_files for match in PRINTED_THEOREM.finditer(text)})


def lock_statements(export: LeanExport, theorems: Collection[str], own: Collection[str]) -> dict[str, str]:
    """Compute the digests that the lock file holds.

    Parameters
    ----------
    export : LeanExport
        The export of the proofs.
    theorems : Collection[str]
        The names of the main theorems.
    own : Collection[str]
        The names of the constants that this repository defines. Each other constant counts for the line ``library``.

    Returns
    -------
    dict[str, str]
        The digest of each theorem and of each definition of this repository that a statement reaches, and the
        digest of ``library``.

    """
    own_names = frozenset(own)
    digests: dict[str, str] = {}
    library: dict[str, str] = {}
    waiting = list(theorems)
    while waiting:
        name = waiting.pop()
        if name in digests or name in library:
            continue
        constant = export.digest_constant(name)
        (digests if name in own_names else library)[name] = constant.digest[:DIGEST_LENGTH]
        waiting.extend(constant.uses)
    parts = [part for name in sorted(library) for part in (name, library[name])]
    return {LIBRARY: digest_of(*parts)[:DIGEST_LENGTH], **dict(sorted(digests.items()))}


def write_lock(digests: Mapping[str, str]) -> str:
    """Write the text of the lock file.

    Parameters
    ----------
    digests : Mapping[str, str]
        The digest of each name.

    Returns
    -------
    str
        The text, with one line for each name.

    """
    return HEADER + "".join(f"{digest} {name}\n" for name, digest in digests.items())


def read_lock(text: str) -> dict[str, str]:
    """Read the text of the lock file.

    Parameters
    ----------
    text : str
        The text that ``write_lock`` wrote.

    Returns
    -------
    dict[str, str]
        The digest of each name.

    """
    rows = (line.split(" ", maxsplit=1) for line in text.splitlines() if line and not line.startswith("#"))
    return {name: digest for digest, name in rows}


def compare_locks(locked: Mapping[str, str], current: Mapping[str, str]) -> LockChanges:
    """Compare the lock file with the proofs.

    Parameters
    ----------
    locked : Mapping[str, str]
        The digests of the lock file.
    current : Mapping[str, str]
        The digests of the proofs.

    Returns
    -------
    LockChanges
        The names that differ.

    """
    return LockChanges(
        added=sorted(current.keys() - locked.keys()),
        removed=sorted(locked.keys() - current.keys()),
        changed=sorted(name for name in locked.keys() & current.keys() if locked[name] != current[name]),
    )
