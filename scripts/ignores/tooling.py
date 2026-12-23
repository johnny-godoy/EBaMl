"""Fail unless every workaround of the other tools carries a written reason, and no rule repeats too often.

``scripts/ignores/sites.py`` finds the workarounds of the Python code, and ``scripts/ignores/native.py`` those of Rust
and Lean. This script finds those of the other tools, and checks them by the same rules
(``.claude/rules/prek-and-ignores.md``):

* Comments: ``zizmor: ignore``, ``nosemgrep``, ``trufflehog:ignore``, ``trivy:ignore``, ``shellcheck disable``,
  ``jscpd:ignore-start``, ``deptry: ignore``, ``html-validate-disable``, the ``Assume`` of Nagini, and the
  ``verifier::external``, ``assume`` and ``admit`` of Verus. The reason is `` -- <reason>`` on the same line.
* Settings: the rules of ``.github/zizmor.yml``, the entries of an ignore file (``IGNORE_FILES``), the ignore keys of
  import-linter and deptry, and the ``exclude`` and ``-shellcheck=`` of ``prek.toml``. The reason is a ``# reason: ...``
  comment block directly above.

Run it as a module from the repo root: ``uv run python -m scripts.ignores.tooling``.
"""

import io
import re
import sys
import tokenize
from collections.abc import Iterator, Mapping
from pathlib import Path

import yaml

from scripts.ignores.native import COMMENT, block_reason
from scripts.ignores.repeats import find_repeats
from scripts.ignores.sites import ROOT, Site, repo_files

# vendored code, downloads, build output and the test data of the semgrep rules, which holds bad code on purpose
SKIPPED_PARTS = frozenset({"vendor", ".lake", "target", "node_modules", "semgrep", "baml_sdk", ".baml", "dist"})
CODE_SUFFIXES = frozenset({".yml", ".yaml", ".toml", ".ts", ".js", ".mjs", ".html", ".sh", ".baml"})
IGNORE_FILES = frozenset({".semgrepignore", ".trivyignore", ".gitleaksignore"})

HTML_MARKER = ("html-validate", re.compile(r"<!--\s*html-validate-disable(?:-\w+)?(?:\s+(?P<rules>(?!--)[\w/,-]+))?"))
MARKERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("zizmor", re.compile(r"#\s*zizmor:\s*ignore\[(?P<rules>[^\]]*)\]")),
    ("semgrep", re.compile(r"(?:#|//)\s*nosemgrep\b(?::\s*(?P<rules>[\w.-]+(?:\s*,\s*[\w.-]+)*))?")),
    ("trufflehog", re.compile(r"(?:#|//)\s*trufflehog:ignore")),
    ("trivy", re.compile(r"(?:#|//)\s*trivy:ignore(?::(?P<rules>\S+))?")),
    ("shellcheck", re.compile(r"#\s*shellcheck\s+disable=(?P<rules>[\w,]+)")),
    ("jscpd", re.compile(r"(?:#|//)\s*jscpd:ignore-start")),
    ("deptry", re.compile(r"#\s*deptry:\s*ignore(?:\[(?P<rules>[^\]]*)\])?")),
    ("nagini", re.compile(r"#\s*@.*\bAssume\(")),
    HTML_MARKER,
)
VERUS_MARKER = ("verus", re.compile(r"#!?\[verifier::external\w*|\b(?:assume|admit)\("))
# matched right after the marker, so that the reason of another tool on the same line does not count
COMMENT_REASON: re.Pattern[str] = re.compile(r"\s+--\s+(?P<text>.*?)\s*(?:-->)?\s*$")

# A rule that a project rule file tells the author to silence on each line that needs it, so no shared fix exists.
REPEATABLE: Mapping[tuple[str, str], str] = {
    ("semgrep", "ebaml-return-attrs-not-container"): "types.md asks for one ignore where a container is the data",
    ("semgrep", "ebaml-no-object-type"): "types.md asks for one ignore where a value of any type is inspected",
}


def _python_comments(source: str) -> Iterator[tuple[int, str]]:
    # real comment tokens, so that a marker inside a string is not a workaround
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            yield token.start[0], token.string


def _markers(path: Path) -> tuple[tuple[str, re.Pattern[str]], ...]:
    if path.suffix == ".py" or path.suffix in CODE_SUFFIXES:
        return MARKERS
    if path.suffix == ".rs":
        return (*MARKERS, VERUS_MARKER)
    # the text of a Markdown page names markers, so only the comment of html-validate acts on the built page
    return (HTML_MARKER,) if path.suffix == ".md" else ()


def comment_sites(name: str, source: str) -> list[Site]:
    """Find the suppression comments of the other tools in a file.

    Parameters
    ----------
    name: str
        The repo-relative path of the file.
    source: str
        The source code of the file.

    Returns
    -------
    list[Site]
        One site for each rule of each comment.

    """
    path = Path(name)
    markers = _markers(path)
    lines = _python_comments(source) if path.suffix == ".py" else enumerate(source.splitlines(), start=1)
    sites: list[Site] = []
    for number, text in lines:
        # a comment of Rust is prose about the code, so it holds no assume of Verus
        prose = path.suffix == ".rs" and text.lstrip().startswith("//")
        for program, pattern in markers:
            if prose and program == "verus":
                continue
            if match := pattern.search(text):
                reason = COMMENT_REASON.match(text[match.end() :])
                reason_text = reason["text"] if reason else ""
                rules = match.groupdict().get("rules") or f"{program} ignore"
                sites += [Site(program, name, number, rule.strip(), reason_text) for rule in rules.split(",")]
    return sites


def _reason_above(lines: list[str], number: int, *, across_group: bool = False) -> str:
    return block_reason(lines, number, COMMENT["toml"], across_group=across_group)


def _zizmor_sites(name: str, source: str) -> Iterator[Site]:
    lines = source.splitlines()
    for rule, settings in (yaml.safe_load(source) or {}).get("rules", {}).items():
        if {"disable", "ignore"} & set(settings):
            number = next(number for number, text in enumerate(lines, start=1) if text.strip() == f"{rule}:")
            yield Site("zizmor", name, number, rule, _reason_above(lines, number))


def _toml_sites(name: str, source: str) -> Iterator[Site]:
    lines = source.splitlines()
    table = ""
    for number, text in enumerate(lines, start=1):
        stripped = text.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            table = stripped.strip("[]")
        program = what = ""
        if name == "prek.toml" and (match := re.search(r"\bexclude\s*=|-shellcheck=(?=[\"'])", text)):
            program, what = "prek", match[0].rstrip(" =") or match[0]
        elif name == "pyproject.toml" and (match := re.match(r"(?P<key>ignore_imports)\s*=", stripped)):
            program, what = "import-linter", match["key"]
        elif table.startswith("tool.deptry") and (match := re.match(r"(\w*(?:ignore|exclude)\w*)\s*=", stripped)):
            program, what = "deptry", match[1]
        if program and not stripped.startswith("#"):
            # the reason of an inline hook or of a key stands directly above its line
            yield Site(program, name, number, what, _reason_above(lines, number))


def _ignore_file_sites(name: str, source: str) -> Iterator[Site]:
    lines = source.splitlines()
    for number, text in enumerate(lines, start=1):
        if text.strip() and not text.startswith("#"):
            reason = _reason_above(lines, number, across_group=True)
            yield Site(Path(name).name.removeprefix(".").removesuffix("ignore"), name, number, text.strip(), reason)


def file_sites(name: str, source: str) -> list[Site]:
    """Find every workaround of the other tools in one file.

    Parameters
    ----------
    name: str
        The repo-relative path of the file.
    source: str
        The contents of the file.

    Returns
    -------
    list[Site]
        The sites of its comments and, for a config or an ignore file, of its settings.

    """
    if Path(name).name in IGNORE_FILES:
        return list(_ignore_file_sites(name, source))
    sites = comment_sites(name, source)
    if name == ".github/zizmor.yml":
        sites += _zizmor_sites(name, source)
    elif name in {"prek.toml", "pyproject.toml"}:
        sites += _toml_sites(name, source)
    return sites


def find_tool_sites(root: Path = ROOT) -> list[Site]:
    """Collect every workaround of the other tools.

    Parameters
    ----------
    root: Path
        The repo root.

    Returns
    -------
    list[Site]
        All sites, ordered by file and line.

    """
    sites: list[Site] = []
    for name in repo_files():
        path = Path(name)
        known = path.name in IGNORE_FILES or path.suffix in CODE_SUFFIXES | {".py", ".rs", ".md"}
        if known and not SKIPPED_PARTS.intersection(path.parts):
            sites += file_sites(name, (root / path).read_text(encoding="utf-8"))
    return sorted(sites, key=lambda site: (site.file, site.line, site.program))


def main() -> int:
    """Report each workaround with no reason or a thin one, and each rule that repeats beyond the limit.

    Returns
    -------
    int
        The process exit code: 0 if every workaround is justified and no rule repeats too often, 1 otherwise.

    """
    sites = find_tool_sites()
    errors = [
        f"{site.location} ({site.program}): {problem} - explain why it cannot be fixed, or remove the workaround"
        for site in sites
        if (problem := site.reason_problem)
    ]
    limited = [site for site in sites if (site.program, site.what) not in REPEATABLE]
    errors += [repeat.message for repeat in find_repeats(limited)]
    for error in errors:
        sys.stderr.write(f"{error}\n")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
