"""Tests of the lock of the theorem statements."""

from scripts.verification.lean_export import LeanExport
from scripts.verification.statement_lock import (
    LIBRARY,
    LockChanges,
    compare_locks,
    lock_statements,
    main_theorems,
    read_lock,
    write_lock,
)

THEOREM = "bound"
OWN = ["bound", "limit", "helper", "unused"]


def export_of(limit_value: str = "1", library_value: str = "5", statement: int = 4) -> LeanExport:
    """Read an export where the statement of ``bound`` uses ``limit``, which uses ``helper`` and ``Nat.five``.

    Returns
    -------
    LeanExport
        The export.

    """
    lines = [
        *(f'{{"in":{index},"str":{{"pre":0,"str":"{name}"}}}}' for index, name in enumerate(OWN, start=1)),
        '{"in":5,"str":{"pre":0,"str":"five"}}',
        '{"ie":0,"sort":0}',
        f'{{"ie":1,"natVal":"{limit_value}"}}',
        f'{{"ie":2,"natVal":"{library_value}"}}',
        '{"const":{"name":3,"us":[]},"ie":3}',
        '{"const":{"name":2,"us":[]},"ie":4}',
        '{"const":{"name":5,"us":[]},"ie":5}',
        '{"app":{"arg":5,"fn":3},"ie":6}',
        '{"def":{"levelParams":[],"name":5,"type":0,"value":2}}',
        '{"def":{"levelParams":[],"name":3,"type":0,"value":1}}',
        '{"def":{"levelParams":[],"name":2,"type":0,"value":6}}',
        '{"def":{"levelParams":[],"name":4,"type":0,"value":1}}',
        f'{{"thm":{{"levelParams":[],"name":1,"type":{statement},"value":0}}}}',
    ]
    export = LeanExport()
    for line in lines:
        export.add_line(line.encode())
    return export


def changes(export: LeanExport) -> LockChanges:
    """Compare an export with the lock of the unchanged one.

    Returns
    -------
    LockChanges
        The names that differ.

    """
    return compare_locks(lock_statements(export_of(), [THEOREM], OWN), lock_statements(export, [THEOREM], OWN))


def test_the_main_theorems_are_the_printed_ones() -> None:
    files = ["/-! text -/\n#print axioms Topic.second\n#print axioms Topic.first\n", "#print axioms Other.x'\n"]

    assert main_theorems(files) == ["Other.x'", "Topic.first", "Topic.second"]


def test_the_lock_holds_each_constant_that_a_statement_reaches() -> None:
    assert list(lock_statements(export_of(), [THEOREM], OWN)) == [LIBRARY, "bound", "helper", "limit"]


def test_unchanged_proofs_fit_the_lock() -> None:
    assert changes(export_of()).describe() == []


def test_a_weaker_definition_under_the_same_statement_does_not_fit_the_lock() -> None:
    assert changes(export_of(limit_value="2")).describe() == ["helper: the meaning changed"]


def test_a_changed_library_constant_changes_the_line_of_the_library() -> None:
    assert changes(export_of(library_value="6")).describe() == ["library: the meaning changed"]


def test_a_statement_that_drops_a_definition_does_not_fit_the_lock() -> None:
    assert changes(export_of(statement=3)).describe() == [
        "limit: in the lock, but no statement uses it",
        "bound: the meaning changed",
        "library: the meaning changed",
    ]


def test_a_new_theorem_does_not_fit_the_lock() -> None:
    current = lock_statements(export_of(), [THEOREM, "unused"], OWN)

    assert compare_locks(lock_statements(export_of(), [THEOREM], OWN), current).describe() == [
        "unused: not in the lock",
    ]


def test_the_reader_reads_what_the_writer_wrote() -> None:
    digests = {"library": "0f", "Topic.«a name»": "1e"}

    assert read_lock(write_lock(digests)) == digests
