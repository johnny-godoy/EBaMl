"""Tests of the reader of Lean export files."""

from pathlib import Path

import pytest
from scripts.verification.lean_export import LeanExport, digest_of, missing_constants, read_export

# the names 1 to 7: Nat, limit, small, bound, one, Nat.zero, u
NAMES = [
    '{"in":1,"str":{"pre":0,"str":"Nat"}}',
    '{"in":2,"str":{"pre":0,"str":"limit"}}',
    '{"in":3,"str":{"pre":0,"str":"small"}}',
    '{"in":4,"str":{"pre":0,"str":"bound"}}',
    '{"in":5,"str":{"pre":0,"str":"one"}}',
    '{"in":6,"str":{"pre":1,"str":"zero"}}',
    '{"in":7,"str":{"pre":0,"str":"u"}}',
]
EXPRESSIONS = [
    '{"ie":0,"sort":0}',
    '{"const":{"name":1,"us":[]},"ie":1}',
    '{"ie":2,"natVal":"1"}',
    '{"const":{"name":2,"us":[]},"ie":3}',
    '{"const":{"name":3,"us":[]},"ie":4}',
    '{"app":{"arg":3,"fn":4},"ie":5}',
    '{"forallE":{"binderInfo":"default","body":5,"name":5,"type":1},"ie":6}',
    '{"const":{"name":5,"us":[]},"ie":7}',
]
DECLARATIONS = [
    '{"axiom":{"isUnsafe":false,"levelParams":[],"name":3,"type":1}}',
    '{"def":{"levelParams":[],"name":2,"type":1,"value":2}}',
    '{"def":{"levelParams":[],"name":5,"type":1,"value":2}}',
    '{"thm":{"levelParams":[],"name":4,"type":6,"value":7}}',
]


def export_of(*replacements: tuple[str, str]) -> LeanExport:
    """Read the small export, with some texts replaced.

    Returns
    -------
    LeanExport
        The export.

    """
    export = LeanExport()
    for line in ['{"meta":{}}', *NAMES, '{"il":1,"succ":0}', *EXPRESSIONS, *DECLARATIONS]:
        changed = line
        for old, new in replacements:
            changed = changed.replace(old, new)
        export.add_line(changed.encode())
    return export


def test_a_digest_keeps_the_borders_of_the_texts() -> None:
    assert digest_of("ab", "c") != digest_of("a", "bc")


def test_the_reader_gives_each_constant_its_full_name(tmp_path: Path) -> None:
    file = tmp_path / "export.ndjson"
    file.write_text("\n".join([*NAMES, *EXPRESSIONS, *DECLARATIONS]) + "\n", encoding="utf-8")

    export = read_export(file)

    assert sorted(export.constants) == ["bound", "limit", "one", "small"]
    assert export.names[6] == "Nat.zero"


def test_a_digest_names_the_constants_of_a_statement_and_not_those_of_the_proof() -> None:
    assert export_of().digest_constant("bound").uses == {"Nat", "small", "limit"}


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('"app":{"arg":3,"fn":4}', '"app":{"arg":4,"fn":4}'),
        ('"body":5,"name":5,"type":1', '"body":5,"name":5,"type":0'),
    ],
)
def test_a_changed_statement_changes_the_digest(old: str, new: str) -> None:
    assert export_of((old, new)).digest_constant("bound").digest != export_of().digest_constant("bound").digest


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('"type":6,"value":7', '"type":6,"value":3'),
        ('"binderInfo":"default"', '"binderInfo":"implicit"'),
        ('"body":5,"name":5', '"body":5,"name":7'),
    ],
    ids=["proof", "binder kind", "name of the bound variable"],
)
def test_a_change_that_keeps_the_meaning_of_a_statement_keeps_the_digest(old: str, new: str) -> None:
    assert export_of((old, new)).digest_constant("bound") == export_of().digest_constant("bound")


def test_a_changed_value_changes_the_digest_of_a_definition() -> None:
    changed = export_of(('"natVal":"1"', '"natVal":"2"'))

    assert changed.digest_constant("limit").digest != export_of().digest_constant("limit").digest


def expression_digest(*rows: str) -> str:
    """Compute the digest of an axiom whose type is the last of the expressions.

    Returns
    -------
    str
        The digest.

    """
    export = LeanExport()
    levels = ['{"il":1,"succ":0}', '{"il":2,"max":[0,1]}', '{"il":3,"imax":[0,1]}', '{"il":4,"param":7}']
    for line in [*NAMES, *levels, *rows, f'{{"axiom":{{"levelParams":[7],"name":4,"type":{len(rows) - 1}}}}}']:
        export.add_line(line.encode())
    return export.digest_constant("bound").digest


def test_each_kind_of_expression_has_a_digest_of_its_own() -> None:
    base = '{"ie":0,"sort":0}'
    rows = [
        *(f'{{"ie":1,"sort":{level}}}' for level in range(5)),
        '{"bvar":0,"ie":1}',
        '{"bvar":1,"ie":1}',
        '{"ie":1,"natVal":"0"}',
        '{"ie":1,"strVal":"0"}',
        '{"const":{"name":1,"us":[]},"ie":1}',
        '{"const":{"name":1,"us":[1]},"ie":1}',
        '{"ie":1,"mdata":{"data":{},"expr":0}}',
        '{"ie":1,"proj":{"idx":0,"struct":0,"typeName":1}}',
        '{"ie":1,"proj":{"idx":1,"struct":0,"typeName":1}}',
        '{"ie":1,"lam":{"binderInfo":"default","body":0,"name":5,"type":0}}',
        '{"forallE":{"binderInfo":"default","body":0,"name":5,"type":0},"ie":1}',
        '{"ie":1,"letE":{"body":0,"name":5,"nondep":false,"type":0,"value":0}}',
    ]

    assert len({expression_digest(base, row) for row in rows}) == len(rows)


def test_the_parts_of_an_inductive_type_share_one_digest() -> None:
    def member(name: int, **extra: str) -> str:
        fields = "".join(f',"{key}":{value}' for key, value in extra.items())
        return f'{{"levelParams":[],"name":{name},"type":0{fields}}}'

    def read(rule: int) -> LeanExport:
        export = LeanExport()
        recursor = member(5, rules=f'[{{"ctor":6,"nfields":0,"rhs":{rule}}}]')
        group = f'{{"inductive":{{"ctors":[{member(6)}],"recs":[{recursor}],"types":[{member(1, numParams="0")}]}}}}'
        for line in [*NAMES, *EXPRESSIONS, group]:
            export.add_line(line.encode())
        return export

    digests = {read(2).digest_constant(name).digest for name in ("Nat", "Nat.zero", "one")}

    assert len(digests) == 1
    assert digests != {read(1).digest_constant("Nat").digest}


def test_expressions_out_of_order_are_an_error() -> None:
    with pytest.raises(ValueError, match="not in order at 2"):
        export_of(('"ie":2', '"ie":9')).digest_constant("limit")


def test_a_missing_constant_is_an_error() -> None:
    with pytest.raises(KeyError):
        export_of().digest_constant("absent")


def test_the_missing_names_are_listed_in_order() -> None:
    assert missing_constants(export_of(), ["zeta", "bound", "alpha"]) == ["alpha", "zeta"]
