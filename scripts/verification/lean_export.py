"""Read a Lean export file, and compute a digest of each constant that a theorem statement uses.

``leanexport`` writes the constants of compiled Lean modules as one JSON object on each line. A name, a level or an
expression has an index, and a later line refers to it by that index. The file has no Lean code to run, so a check
that reads it does not depend on what the modules did when Lean built them.

The digest of an expression covers its structure and the names of the constants in it. It leaves out the names of the
bound variables and the kind of each binder (explicit or implicit), because they do not change what a statement says.
"""

import hashlib
import os
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import Any

import attrs
import msgspec

DECLARATIONS = (b'{"axiom"', b'{"def"', b'{"thm"', b'{"opaque"', b'{"quot"', b'{"inductive"')
# the fields of each kind of expression that hold an expression, in the order of the digest
CHILDREN = {
    "app": ("fn", "arg"),
    "lam": ("type", "body"),
    "forallE": ("type", "body"),
    "letE": ("type", "value", "body"),
    "proj": ("struct",),
    "mdata": ("expr",),
    "bvar": (),
    "sort": (),
    "const": (),
    "natVal": (),
    "strVal": (),
}


def digest_of(*parts: str) -> str:
    """Compute the SHA-256 digest of a list of texts.

    Parameters
    ----------
    parts : str
        The texts. The digest covers the length of each one, so two different lists never share their input.

    Returns
    -------
    str
        The digest in hexadecimal.

    """
    return hashlib.sha256(b"".join(b"%d:%s" % (len(part.encode()), part.encode()) for part in parts)).hexdigest()


@attrs.frozen
class Constant:
    """One constant of the export, with the parts that decide what it means."""

    name: str
    kind: str
    facts: str
    expressions: tuple[int, ...]


@attrs.frozen
class ConstantDigest:
    """The digest of one constant, and the names of the constants that it uses."""

    digest: str
    uses: frozenset[str]


@attrs.define
class LeanExport:
    """The content of an export file. The expressions stay unparsed until a digest needs them."""

    names: dict[int, str] = attrs.field(factory=lambda: {0: ""})
    levels: dict[int, str] = attrs.field(factory=lambda: {0: "0"})
    expression_lines: list[bytes] = attrs.field(factory=list)
    constants: dict[str, Constant] = attrs.field(factory=dict)
    _digests: dict[int, str] = attrs.field(factory=dict)
    _children: dict[int, tuple[int, ...]] = attrs.field(factory=dict)
    _used: dict[int, str] = attrs.field(factory=dict)

    def add_line(self, line: bytes) -> None:
        """Add one line of the file.

        Parameters
        ----------
        line : bytes
            One JSON object.

        """
        if line.startswith(b'{"in"'):
            self._add_name(msgspec.json.decode(line))
        elif line.startswith(b'{"il"'):
            self._add_level(msgspec.json.decode(line))
        elif line.startswith(DECLARATIONS):
            self._add_declaration(msgspec.json.decode(line))
        elif not line.startswith(b'{"meta"'):
            self.expression_lines.append(line)

    def digest_constant(self, name: str) -> ConstantDigest:
        """Compute the digest of a constant.

        The digest of a theorem covers its statement and not its proof. The digest of each other constant covers its
        value too. The digest names the constants that it uses, and does not cover what they mean.

        Parameters
        ----------
        name : str
            The name of the constant. A missing name raises ``KeyError``.

        Returns
        -------
        ConstantDigest
            The digest, and the names of the constants in the covered expressions.

        """
        constant = self.constants[name]
        reached = self._read_expressions(constant.expressions)
        for index in sorted(reached):  # an expression refers only to earlier lines
            if index not in self._digests:
                self._digests[index] = self._digest_expression(index)
        parts = [self._digests[index] for index in constant.expressions]
        return ConstantDigest(
            digest=digest_of(constant.kind, constant.facts, *parts),
            uses=frozenset(self._used[index] for index in reached if index in self._used),
        )

    def _add_name(self, row: dict[str, Any]) -> None:
        part = row["str"] if "str" in row else row["num"]
        prefix = self.names[part["pre"]]
        last = part["str"] if "str" in row else str(part["i"])
        self.names[row["in"]] = f"{prefix}.{last}" if prefix else last

    def _add_level(self, row: dict[str, Any]) -> None:
        if "param" in row:
            level = self.names[row["param"]]
        elif "succ" in row:
            level = f"(succ {self.levels[row['succ']]})"
        else:
            kind = "max" if "max" in row else "imax"
            level = f"({kind} {' '.join(self.levels[index] for index in row[kind])})"
        self.levels[row["il"]] = level

    def _add_declaration(self, row: dict[str, Any]) -> None:
        ((kind, body),) = row.items()
        if kind == "inductive":
            members = [*body["types"], *body["ctors"], *body["recs"]]
            # the parts of one inductive type have one meaning, so each of them has the digest of the whole
            expressions = [member["type"] for member in members]
            expressions += [rule["rhs"] for member in body["recs"] for rule in member["rules"]]
            facts = " ".join(f"{self._facts(member)} {member.get('numParams')}" for member in members)
            for member in members:
                name = self.names[member["name"]]
                self.constants[name] = Constant(name, kind, facts, tuple(expressions))
            return
        name = self.names[body["name"]]
        value = (body["value"],) if kind in {"def", "opaque"} else ()
        self.constants[name] = Constant(name, kind, self._facts(body), (body["type"], *value))

    def _facts(self, body: dict[str, Any]) -> str:
        return " ".join([self.names[body["name"]], *(self.names[index] for index in body["levelParams"])])

    def _read_expressions(self, roots: Iterable[int]) -> set[int]:
        reached: set[int] = set()
        waiting = list(roots)
        while waiting:
            index = waiting.pop()
            if index in reached:
                continue
            reached.add(index)
            if index not in self._children:
                kind, body = self._expression(index)
                self._children[index] = tuple(body[field] for field in CHILDREN[kind])
                if kind == "const":
                    self._used[index] = self.names[body["name"]]
                elif kind == "proj":
                    self._used[index] = self.names[body["typeName"]]
            waiting.extend(self._children[index])
        return reached

    def _expression(self, index: int) -> tuple[str, Any]:
        row = msgspec.json.decode(self.expression_lines[index])
        if row.pop("ie") != index:
            msg = f"the expressions of the export are not in order at {index}"
            raise ValueError(msg)
        ((kind, body),) = row.items()
        return kind, body

    def _digest_expression(self, index: int) -> str:
        kind, body = self._expression(index)
        facts: list[str] = []
        if kind == "sort":
            facts = [self.levels[body]]
        elif kind == "const":
            facts = [self.names[body["name"]], *(self.levels[level] for level in body["us"])]
        elif kind == "proj":
            facts = [self.names[body["typeName"]], str(body["idx"])]
        elif not CHILDREN[kind]:
            facts = [str(body)]
        return digest_of(kind, *facts, *(self._digests[child] for child in self._children[index]))


def read_export(path: str | os.PathLike[str]) -> LeanExport:
    """Read an export file.

    Parameters
    ----------
    path : str | os.PathLike[str]
        The file that ``leanexport`` wrote.

    Returns
    -------
    LeanExport
        The names, the levels, the expressions and the constants of the file.

    """
    export = LeanExport()
    with Path(path).open("rb") as file:
        for line in file:
            export.add_line(line)
    return export


def missing_constants(export: LeanExport, names: Collection[str]) -> list[str]:
    """List the names that the export does not hold.

    Parameters
    ----------
    export : LeanExport
        The export file.
    names : Collection[str]
        The names that it must hold.

    Returns
    -------
    list[str]
        The missing names, in order.

    """
    return sorted(set(names) - export.constants.keys())
