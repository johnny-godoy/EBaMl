"""Tests for the deprecation warning, and the guard of each deprecated name of the package."""

import ast
import importlib
import re
import tomllib
from collections.abc import Iterable
from pathlib import Path

import attrs
import pytest
from beartype import beartype
from scripts.release.changelog import format_version
from scripts.release.version import pending_version

from ebaml.core import deprecation
from ebaml.core.deprecation import warn_deprecated

ROOT = Path(__file__).resolve().parents[4]
COMMENT: re.Pattern[str] = re.compile(r"<!--.*?-->", re.DOTALL)
DEPRECATED_SECTION: re.Pattern[str] = re.compile(r"^### Deprecated\s*$(.*?)(?=^##|\Z)", re.MULTILINE | re.DOTALL)
MAJOR_RELEASE: re.Pattern[str] = re.compile(r"([1-9]\d*)\.0\.0")


@attrs.frozen
class DeprecatedName:
    """The literal arguments of one call of ``warn_deprecated``."""

    name: str
    removed_in: str


def deprecated_names(source: str) -> list[DeprecatedName]:
    """Read each call of ``warn_deprecated`` in a source text. An argument that is no literal fails the test.

    Returns
    -------
    list[DeprecatedName]
        The deprecated names, in the order of the text.

    """
    calls = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and ast.unparse(node.func).rpartition(".")[2] == "warn_deprecated"
    ]
    found: list[DeprecatedName] = []
    for call in calls:
        keywords = {keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords}
        found.append(DeprecatedName(ast.literal_eval(call.args[0]), keywords["removed_in"]))
    return found


def problems(names: Iterable[DeprecatedName], changelog_texts: Iterable[str], version: str) -> list[str]:
    """List each deprecated name that the changelog does not announce, or whose release of removal is wrong.

    Returns
    -------
    list[str]
        One message for each problem.

    """
    visible = [COMMENT.sub("", text) for text in changelog_texts]
    announced = "\n".join(match[1] for text in visible for match in DEPRECATED_SECTION.finditer(text))
    current_major = int(version.partition(".")[0])
    found: list[str] = []
    for deprecated in names:
        if f"`{deprecated.name}`" not in announced:
            found.append(f"{deprecated.name} has no Deprecated entry in the changelog")
        release = MAJOR_RELEASE.fullmatch(deprecated.removed_in)
        if release is None:
            found.append(f"{deprecated.name} names {deprecated.removed_in}, which is no MAJOR release")
        elif int(release[1]) <= current_major:
            found.append(f"{deprecated.name} must be removed: ebaml is at {version}")
    return found


def next_release(root: Path) -> str:
    """Read the version that the pending fragments give to the next release.

    The release workflow raises the version after the merge. A check of the current version would pass in the pull
    request with the breaking entry, and would then fail in the release.

    Returns
    -------
    str
        The next version, or the version of ``pyproject.toml`` if no fragment waits for a release.

    """
    pending = pending_version(root)
    if pending is not None:
        return format_version(pending)
    version: str = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    return version


def test_the_warning_names_the_replacement_and_the_release_that_removes_the_name() -> None:
    message = r"^old is deprecated and ebaml 2\.0\.0 removes it\. Use new instead\.$"
    with pytest.warns(DeprecationWarning, match=message):
        warn_deprecated("old", replacement="new", removed_in="2.0.0")


def test_the_warning_points_at_the_line_of_the_user_and_not_into_the_package(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Python shows a DeprecationWarning by default only when it points at the code of the user. beartype puts a
    # function of its own between the user and each function of ebaml.
    (tmp_path / "fake_module.py").write_text(
        "from ebaml.core.deprecation import warn_deprecated\n\n\n"
        'def old() -> None:\n    warn_deprecated("old", replacement="new", removed_in="2.0.0")\n',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(tmp_path)
    # a deprecated function lives in the package, so the folder of the fake module stands for the package
    monkeypatch.setattr(deprecation, "PACKAGE_DIRECTORY", str(tmp_path))
    old = beartype(importlib.import_module("fake_module").old)
    with pytest.warns(DeprecationWarning, match="old is deprecated") as caught:
        old()
    assert [warning.filename for warning in caught] == [__file__]


def test_the_warning_of_a_deprecated_field_points_at_the_line_that_builds_the_object(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # attrs compiles __init__ under a file name of its own, and a warning that points there is hidden by default
    (tmp_path / "fake_options.py").write_text(
        "import attrs\nfrom ebaml.core.deprecation import warn_deprecated\n\n\n"
        "@attrs.frozen\nclass Options:\n    mode: str\n\n"
        "    def __attrs_post_init__(self) -> None:\n"
        '        warn_deprecated("Options.mode", replacement="new", removed_in="2.0.0")\n',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(deprecation, "PACKAGE_DIRECTORY", str(tmp_path))
    options_class = importlib.import_module("fake_options").Options
    with pytest.warns(DeprecationWarning, match=r"Options\.mode is deprecated") as caught:
        options_class("text")
    assert [warning.filename for warning in caught] == [__file__]


def test_only_the_files_of_the_package_are_skipped() -> None:
    directory = Path(deprecation.__file__).parents[1]
    assert str(directory / "core" / "deprecation.py").startswith(deprecation.PACKAGE_DIRECTORY)
    assert not str(directory.with_name("ebaml_app") / "main.py").startswith(deprecation.PACKAGE_DIRECTORY)


def test_each_deprecated_name_of_the_package_is_announced_and_has_a_later_release_of_removal() -> None:
    sources = sorted((ROOT / "src" / "ebaml").rglob("*.py"))
    names = [name for path in sources for name in deprecated_names(path.read_text(encoding="utf-8"))]
    changelogs = [ROOT / "CHANGELOG.md", *(ROOT / "changelog.d").glob("*.md")]
    assert problems(names, [path.read_text(encoding="utf-8") for path in changelogs], next_release(ROOT)) == []


@pytest.mark.parametrize(
    ("fragment", "expected"),
    [("", "1.3.0"), ("### Fixed\n\n- A fix.\n", "1.3.1"), ("### Changed\n\n- **BREAKING:** A break.\n", "2.0.0")],
)
def test_the_guard_reads_the_version_of_the_next_release(tmp_path: Path, fragment: str, expected: str) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nversion = "1.3.0"\n\n[tool.scriv]\nfragment_directory = "changelog.d"\n',
        encoding="utf-8",
    )
    (tmp_path / "CHANGELOG.md").write_text("## [1.3.0] - 2027-01-02\n", encoding="utf-8")
    (tmp_path / "changelog.d").mkdir()
    if fragment:
        (tmp_path / "changelog.d" / "a.md").write_text(fragment, encoding="utf-8")
    assert next_release(tmp_path) == expected


def test_the_guard_reads_the_literal_arguments_of_each_call() -> None:
    source = 'deprecation.warn_deprecated("Graph.old", replacement="new", removed_in="2.0.0")\nother("x")\n'
    assert deprecated_names(source) == [DeprecatedName("Graph.old", "2.0.0")]


@pytest.mark.parametrize(
    ("changelog", "removed_in", "version", "expected"),
    [
        ("### Deprecated\n\n- `old`: use `new`.\n", "2.0.0", "1.3.0", []),
        ("### Added\n\n- `old`.\n", "2.0.0", "1.3.0", ["old has no Deprecated entry in the changelog"]),
        (
            "### Deprecated\n\n- `other`.\n\n### Fixed\n\n- `old`.\n",
            "2.0.0",
            "1.3.0",
            ["old has no Deprecated entry in the changelog"],
        ),
        (
            "<!--\n### Deprecated\n\n- `old`.\n-->\n",
            "2.0.0",
            "1.3.0",
            ["old has no Deprecated entry in the changelog"],
        ),
        ("### Deprecated\n\n- `old`.\n", "1.4.0", "1.3.0", ["old names 1.4.0, which is no MAJOR release"]),
        ("### Deprecated\n\n- `old`.\n", "2.0.0", "2.0.0", ["old must be removed: ebaml is at 2.0.0"]),
    ],
)
def test_the_guard_finds_a_name_that_breaks_the_deprecation_rule(
    changelog: str,
    removed_in: str,
    version: str,
    expected: list[str],
) -> None:
    assert problems([DeprecatedName("old", removed_in)], [changelog], version) == expected
