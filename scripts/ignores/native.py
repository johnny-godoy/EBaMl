"""Fail unless every workaround in the Rust and the Lean code carries a written reason, and no rule repeats too often.

``scripts/ignores/sites.py`` finds the workarounds of the Python code. This script finds those of the Rust and the Lean
code, and checks them by the same rules (``.claude/rules/prek-and-ignores.md``):

* Rust: ``#[expect(<lint>, reason = "...")]`` and ``#![expect(...)]``. Clippy rejects ``#[allow]`` and an ``expect``
  with no reason, so this script reads the reason to check its length and counts the lints. ``#[rustfmt::skip]`` takes
  its reason in a ``// <reason>`` comment on its line.
* Lean: ``set_option linter.<name> false``, a raised limit (``maxHeartbeats``, ``maxRecDepth``,
  ``exponentiation.threshold``) and ``@[nolint ...]``. The reason is a `` -- <reason>`` comment on the same line, or a
  ``-- reason: ...`` comment block directly above it.
* Config: a lint at level ``allow`` in a ``Cargo.toml``, a key of ``clippy.toml`` or ``rustfmt.toml`` that allows or
  ignores, and a Lean option that turns a linter off in a ``lakefile.toml``. The reason is a ``# reason: ...`` comment
  block directly above the key, or above the first key of a group of keys with no blank line between them.

A generated file (``GENERATED``) and a vendored directory have no reasons to give. Run it as a module from the repo
root: ``uv run python -m scripts.ignores.native``.
"""

import re
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import attrs

from scripts.architecture.size import GENERATED
from scripts.ignores.repeats import find_repeats
from scripts.ignores.sites import ROOT, Site

# vendored code, downloads and build output, which other projects own
SKIPPED_PARTS = frozenset({"vendor", ".lake", "target", ".venv", "node_modules"})
# a quoted reason may hold `]` and `)`, so the body reads each string whole
RUST_EXPECT: re.Pattern[str] = re.compile(
    r"""#!?\[(?:expect|allow)\((?P<body>(?:"(?:[^"\\]|\\.)*"|[^\]"])*?)\)\]""",
    re.DOTALL,
)
RUST_REASON: re.Pattern[str] = re.compile(r"""reason\s*=\s*"(?P<text>(?:[^"\\]|\\.)*)\"""")
RUST_LINT: re.Pattern[str] = re.compile(r"(?P<lint>[A-Za-z_][\w:]*)\s*(?:,|$)")
RUSTFMT_SKIP: re.Pattern[str] = re.compile(r"#!?\[rustfmt::skip\]\s*(?://\s*(?P<reason>.*))?$")
LEAN_WORKAROUND: re.Pattern[str] = re.compile(
    r"(?P<what>set_option\s+(?:linter\.\S+\s+false|(?:maxHeartbeats|maxRecDepth|exponentiation\.threshold|"
    r"synthInstance\.maxHeartbeats)\s+\d+)|@\[nolint[^\]]*\])",
)
LEAN_SAME_LINE_REASON: re.Pattern[str] = re.compile(r"\s--\s+(?P<text>.+)$")
COMMENT: dict[str, re.Pattern[str]] = {
    "lean": re.compile(r"^\s*--\s?(?P<text>.*)$"),
    "toml": re.compile(r"^\s*#\s?(?P<text>.*)$"),
}
REASON_PREFIX: re.Pattern[str] = re.compile(r"^reason:\s*(?P<text>.*)$", re.IGNORECASE)
TOML_KEY: re.Pattern[str] = re.compile(r"""^\s*["']?(?P<key>[\w.-]+)["']?\s*=""")
TOML_HEADER: re.Pattern[str] = re.compile(r"^\s*\[\[?\s*(?P<table>[^\]]+?)\s*\]\]?\s*(?:#.*)?$")
CLIPPY_IGNORE_KEY: re.Pattern[str] = re.compile(r"^(?:allow|allowed)-")
RUSTFMT_IGNORE_KEYS = frozenset({"ignore", "disable_all_formatting", "skip_children"})
LAKE_IGNORE_KEYS = frozenset({"allowNonModules"})


def _block_reason(lines: list[str], line: int, comment: re.Pattern[str], *, across_group: bool) -> str:
    """Read the ``reason:`` comment block above a line, across the keys of its group.

    Parameters
    ----------
    lines: list[str]
        The lines of the file.
    line: int
        The 1-based line of the workaround.
    comment: re.Pattern[str]
        The pattern of a comment line, with the text in the group ``text``.
    across_group: bool
        Whether the block may stand above the first line of a group of lines with no blank line between them.

    Returns
    -------
    str
        The reason, with the lines of the block joined by spaces, or an empty string.

    """
    index = line - 2
    # a group ends at a blank line and at a table header, whose comment block describes the table
    while (
        across_group
        and index >= 0
        and lines[index].strip()
        and not comment.match(lines[index])
        and not TOML_HEADER.match(lines[index])
    ):
        index -= 1
    block: list[str] = []
    while index >= 0 and (match := comment.match(lines[index])):
        block.append(match["text"].strip())
        index -= 1
    block.reverse()
    first = REASON_PREFIX.match(block[0]) if block else None
    if first is None:
        return ""
    return " ".join([first["text"], *block[1:]]).strip()


def rust_sites(name: str, source: str) -> list[Site]:
    """Find the ``expect`` attributes and the ``rustfmt::skip`` attributes of a Rust file.

    Parameters
    ----------
    name: str
        The repo-relative path of the file.
    source: str
        The source code of the file.

    Returns
    -------
    list[Site]
        One site for each lint of each attribute, and one for each skip of rustfmt.

    """
    sites: list[Site] = []
    for match in RUST_EXPECT.finditer(source):
        line = source.count("\n", 0, match.start()) + 1
        body = match["body"]
        reason = RUST_REASON.search(body)
        lints = RUST_LINT.findall(RUST_REASON.sub("", body).strip())
        reason_text = reason["text"] if reason else ""
        sites += [
            Site("clippy" if lint.startswith("clippy::") else "rustc", name, line, lint, reason_text) for lint in lints
        ]
    for number, text in enumerate(source.splitlines(), start=1):
        if skip := RUSTFMT_SKIP.search(text):
            sites.append(Site("rustfmt", name, number, "rustfmt::skip", (skip["reason"] or "").strip()))
    return sites


def lean_sites(name: str, source: str) -> list[Site]:
    """Find the linters that a Lean file turns off, the limits that it raises and its ``nolint`` attributes.

    Parameters
    ----------
    name: str
        The repo-relative path of the file.
    source: str
        The source code of the file.

    Returns
    -------
    list[Site]
        One site for each workaround, with the reason of its line or of the comment block above it.

    """
    lines = source.splitlines()
    sites: list[Site] = []
    for number, text in enumerate(lines, start=1):
        if match := LEAN_WORKAROUND.search(text):
            same_line = LEAN_SAME_LINE_REASON.search(text[match.end() :])
            reason = (
                same_line["text"].strip()
                if same_line
                else _block_reason(lines, number, COMMENT["lean"], across_group=False)
            )
            sites.append(Site("lean", name, number, " ".join(match["what"].split()), reason))
    return sites


@attrs.frozen
class _Leaf:
    """One setting of a parsed TOML document, and the array table that holds it, if any."""

    key: str
    value: Any
    # the header of the array table (``[[lean_lib]]``) and the 0-based index of the table, or None at the top
    array_table: tuple[str, int] | None


@attrs.frozen
class _IgnoreKey:
    """An ignore-style setting of a config, and the dotted path of the key of the line that sets it."""

    program: str
    # the tables and the key of the line, as ``workspace.lints.clippy.panic``, so that a key of the same name in another
    # table does not match
    key_path: str
    what: str
    array_table: tuple[str, int] | None


def _flat(table: dict[str, Any], prefix: str = "", array_table: tuple[str, int] | None = None) -> Iterator[_Leaf]:
    # every leaf of a parsed TOML document, with its dotted key; an array of tables (``[[lean_lib]]``) adds no key part
    for key, value in table.items():
        if isinstance(value, dict):
            yield from _flat(value, f"{prefix}{key}.", array_table)
        elif isinstance(value, list) and value and all(isinstance(item, dict) for item in cast("list[Any]", value)):
            for index, item in enumerate(cast("list[dict[str, Any]]", value)):
                yield from _flat(item, f"{prefix}{key}.", (f"{prefix}{key}", index))
        else:
            yield _Leaf(f"{prefix}{key}", value, array_table)


def _ignore_keys(name: str, data: dict[str, Any]) -> Iterator[_IgnoreKey]:
    """Find each ignore-style entry of a config.

    Parameters
    ----------
    name: str
        The repo-relative path of the config.
    data: dict[str, Any]
        The parsed config.

    Yields
    ------
    _IgnoreKey
        The program, the dotted path of the key of the line, the setting, and the array table that holds it.

    """
    file = Path(name).name
    for leaf in _flat(data):
        parts = leaf.key.split(".")
        if file == "Cargo.toml" and "lints" in parts and leaf.value == "allow":
            # a lint is `name = "allow"` or `name = { level = "allow", ... }`
            lint_parts = parts[:-1] if parts[-1] == "level" else parts
            program = "clippy" if "clippy" in parts else "rustc"
            yield _IgnoreKey(program, ".".join(lint_parts), ".".join(lint_parts), leaf.array_table)
        elif file == "clippy.toml" and CLIPPY_IGNORE_KEY.match(leaf.key) and leaf.value not in ([], False):
            # an empty allow list or `false` allows nothing, so it is no workaround
            yield _IgnoreKey("clippy", leaf.key, leaf.key, leaf.array_table)
        elif file == "rustfmt.toml" and leaf.key in RUSTFMT_IGNORE_KEYS:
            yield _IgnoreKey("rustfmt", leaf.key, leaf.key, leaf.array_table)
        elif file == "lakefile.toml" and "leanOptions" in parts and "linter" in parts and leaf.value is False:
            options_end = parts.index("leanOptions") + 1
            option = ".".join(parts[options_end:])
            yield _IgnoreKey("lean", ".".join(parts[:options_end]), option, leaf.array_table)
        elif file == "lakefile.toml" and parts[-1] in LAKE_IGNORE_KEYS:
            yield _IgnoreKey("lean", leaf.key, parts[-1], leaf.array_table)


def _key_line(lines: list[str], key_path: str, array_table: tuple[str, int] | None) -> int:
    # the 1-based line that sets the key in its own table, inside its array table if it has one; 0 if no line sets it
    start = 0
    if array_table is not None:
        header, index = array_table
        headers = [number for number, text in enumerate(lines) if text.strip() == f"[[{header}]]"]
        start = headers[index]
    table = ""
    for number, text in enumerate(lines[start:], start=start + 1):
        if header_match := TOML_HEADER.match(text):
            if array_table is not None and number > start + 1 and text.strip() == f"[[{array_table[0]}]]":
                return 0
            table = re.sub(r"""\s*\.\s*""", ".", header_match["table"]).replace('"', "").replace("'", "")
        elif (key := TOML_KEY.match(text)) and (f"{table}.{key['key']}" if table else key["key"]) == key_path:
            return number
    return 0


def config_sites(name: str, source: str) -> list[Site]:
    """Find the ignore-style settings of a Cargo, clippy, rustfmt or Lake config.

    Parameters
    ----------
    name: str
        The repo-relative path of the config.
    source: str
        The contents of the config.

    Returns
    -------
    list[Site]
        One site for each setting, on the line that sets its key.

    """
    try:
        data = tomllib.loads(source)
    except tomllib.TOMLDecodeError:
        return []
    lines = source.splitlines()
    sites: list[Site] = []
    for ignore in _ignore_keys(name, data):
        line = _key_line(lines, ignore.key_path, ignore.array_table)
        reason = _block_reason(lines, line, COMMENT["toml"], across_group=True) if line else ""
        sites.append(Site(ignore.program, name, line, ignore.what, reason))
    return sites


def native_files(root: Path = ROOT) -> list[str]:
    """List the Rust, Lean and config files that the project writes.

    Parameters
    ----------
    root: Path
        The repo root.

    Returns
    -------
    list[str]
        Sorted repo-relative paths, without generated files and vendored or downloaded trees.

    """
    patterns = ("rust/**/*.rs", "proofs/**/*.lean", "**/Cargo.toml", "clippy.toml", "rustfmt.toml", "**/lakefile.toml")
    found = {
        path.relative_to(root).as_posix()
        for pattern in patterns
        for path in root.glob(pattern)
        if not SKIPPED_PARTS.intersection(path.relative_to(root).parts)
    }
    return sorted(found - GENERATED)


def find_native_sites(root: Path = ROOT) -> list[Site]:
    """Collect every workaround of the Rust and the Lean code and of their configs.

    Parameters
    ----------
    root: Path
        The repo root.

    Returns
    -------
    list[Site]
        All sites, ordered by file and line.

    """
    readers = {".rs": rust_sites, ".lean": lean_sites, ".toml": config_sites}
    sites: list[Site] = []
    for name in native_files(root):
        path = root / name
        sites += readers[path.suffix](name, path.read_text(encoding="utf-8"))
    return sorted(sites, key=lambda site: (site.file, site.line, site.program))


def main() -> int:
    """Report each workaround with no reason or a thin one, and each rule that repeats beyond the limit.

    Returns
    -------
    int
        The process exit code: 0 if every workaround is justified and no rule repeats too often, 1 otherwise.

    """
    sites = find_native_sites()
    errors = [
        f"{site.location} ({site.program}): {problem} - explain why it cannot be fixed, or remove the workaround"
        for site in sites
        if (problem := site.reason_problem)
    ]
    errors += [repeat.message for repeat in find_repeats(sites)]
    for error in errors:
        sys.stderr.write(f"{error}\n")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
