"""Tests for the check that the next release may hold the breaks of the public API."""

from collections.abc import Callable
from pathlib import Path

import attrs
import griffe
import pytest
from scripts.release import api_breaks

from tests.unit.scripts.conftest import GitRunner
from tests.unit.scripts.release.test_changelog import HEADER, write_project

OLD = """
from pkg.core import Keep, Gone, drop_me
__all__ = ["Keep", "Gone", "drop_me", "stay"]


def stay(first: int, second: int = 1) -> int: ...
"""
NEW = """
from pkg.core import Keep
__all__ = ["Keep", "stay"]


def stay(first: int) -> int: ...
"""
CORE_OLD = "class Keep:\n    pass\n\n\nclass Gone:\n    pass\n\n\ndef drop_me() -> None: ...\n"
CORE_NEW = "class Keep:\n    pass\n\n\nclass Internal:\n    pass\n\n\ndef helper(value: int) -> None: ...\n"
HIDDEN_OLD = "def hidden(first: int) -> None: ...\n"
HIDDEN_NEW = "def hidden() -> None: ...\n"


@attrs.frozen
class FakeLoad:
    """A stand-in for ``griffe.load`` that returns one package whatever the arguments."""

    package: griffe.Module
    references: list[str] = attrs.field(factory=list)

    def __call__(self, _name: str, *, ref: str = "", **_options: str | Path | list[str] | list[Path]) -> griffe.Module:
        """Record the revision and return the package.

        Returns
        -------
        griffe.Module
            The package that the object holds.

        """
        self.references.append(ref)
        return self.package


def load(root: Path, init: str, core: str, hidden: str) -> griffe.Module:
    package = root / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(init, encoding="utf-8")
    (package / "core.py").write_text(core, encoding="utf-8")
    (package / "hidden.py").write_text(hidden, encoding="utf-8")
    return api_breaks.as_module(griffe.load("pkg", search_paths=[root]))


@pytest.fixture
def old_package(tmp_path: Path) -> griffe.Module:
    return load(tmp_path / "old", OLD, CORE_OLD, HIDDEN_OLD)


@pytest.fixture
def new_package(tmp_path: Path) -> griffe.Module:
    return load(tmp_path / "new", NEW, CORE_NEW, HIDDEN_NEW)


def test_exported_paths_resolve_to_the_defining_objects(old_package: griffe.Module) -> None:
    assert api_breaks.exported_paths(old_package) == {
        "Keep": "pkg.core.Keep",
        "Gone": "pkg.core.Gone",
        "drop_me": "pkg.core.drop_me",
        "stay": "pkg.stay",
    }


def test_exported_paths_skip_a_name_that_does_not_resolve(tmp_path: Path) -> None:
    package = load(tmp_path, '__all__ = ["missing"]\n', "", "")
    assert api_breaks.exported_paths(package) == {}


def test_api_breaks_list_removed_names_and_changed_signatures(
    old_package: griffe.Module,
    new_package: griffe.Module,
) -> None:
    assert api_breaks.api_breaks(old_package, new_package) == [
        "pkg.Gone: removed from __all__",
        "pkg.core.Gone: Public object was removed",
        "pkg.core.drop_me: Public object was removed",
        "pkg.drop_me: removed from __all__",
        "pkg.stay: Parameter was removed",
    ]


def test_a_break_of_an_object_that_is_not_exported_is_not_a_break_of_the_api(
    old_package: griffe.Module,
    new_package: griffe.Module,
) -> None:
    assert not any("hidden" in line for line in api_breaks.api_breaks(old_package, new_package))


def test_equal_packages_have_no_break(old_package: griffe.Module) -> None:
    assert api_breaks.api_breaks(old_package, old_package) == []


def moved_packages(tmp_path: Path, new_signature: str) -> tuple[griffe.Module, griffe.Module]:
    init = "from pkg.{module} import drop_me\n__all__ = ['drop_me']\n"
    old = load(tmp_path / "old", init.format(module="core"), "def drop_me(first: int) -> None: ...\n", "")
    new = load(tmp_path / "new", init.format(module="hidden"), "", f"def drop_me({new_signature}) -> None: ...\n")
    return old, new


def test_a_move_of_an_exported_object_to_another_module_is_no_break(tmp_path: Path) -> None:
    # the submodules are internal, and `from pkg import drop_me` works after the move
    assert api_breaks.api_breaks(*moved_packages(tmp_path, "first: int")) == []


def test_a_changed_signature_of_a_moved_object_is_a_break(tmp_path: Path) -> None:
    assert api_breaks.api_breaks(*moved_packages(tmp_path, "")) == ["pkg.hidden.drop_me: Parameter was removed"]


@attrs.frozen
class Project:
    """A repository with a release tag and a changelog, whose API can break against the reference."""

    root: Path
    loader: FakeLoad

    def check(self, version: str, fragment: str) -> int:
        """Write the version and the one pending fragment, and run the check.

        Returns
        -------
        int
            The exit code.

        """
        released = f"{HEADER}## [{version}] - 2027-01-02\n\n- A change.\n"
        write_project(self.root, version, released, {"a.md": fragment} if fragment else {})
        (self.root / "changelog.d" / "README.md").write_text("Mark a break with **BREAKING:**.\n", encoding="utf-8")
        return api_breaks.main(["--base", "origin/main"])


@pytest.fixture
def project(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    old_package: griffe.Module,
    new_package: griffe.Module,
    make_repo: Callable[[Path], Path],
) -> Project:
    root = make_repo(tmp_path / "project")
    loader = FakeLoad(old_package)
    monkeypatch.setattr(api_breaks, "ROOT", root)
    monkeypatch.setattr(api_breaks, "FRAGMENTS", root / "changelog.d")
    monkeypatch.setattr(api_breaks.griffe, "load_git", loader)
    monkeypatch.setattr(api_breaks.griffe, "load", FakeLoad(new_package))
    return Project(root, loader)


FIX = "### Fixed\n\n- A fix.\n"
DEPRECATION = "### Deprecated\n\n- `Gone`.\n"
BREAK = "### Changed\n\n- **BREAKING:** `Gone` and `drop_me` are gone.\n"


@pytest.mark.parametrize("fragment", ["", FIX, f"<!-- **BREAKING:** draft -->\n{FIX}"])
def test_before_1_0_0_a_break_without_a_fragment_that_announces_it_fails(
    project: Project,
    capsys: pytest.CaptureFixture[str],
    fragment: str,
) -> None:
    assert project.check("0.19.6", fragment) == 1
    error = capsys.readouterr().err
    assert "breaks against origin/main:\n  pkg.Gone: removed from __all__" in error
    assert "Add an entry that starts with **BREAKING:**" in error


def test_before_1_0_0_a_fragment_that_announces_the_break_passes_it(
    project: Project,
    git: GitRunner,
    capsys: pytest.CaptureFixture[str],
) -> None:
    git(project.root, "tag", "v0.19.6")
    assert project.check("0.19.6", BREAK) == 0
    assert "A fragment announces it." in capsys.readouterr().out
    assert project.loader.references == ["origin/main"]


@pytest.mark.parametrize(
    ("fragment", "next_release"),
    [("", "has no fragment"), (FIX, "is 1.2.1"), (DEPRECATION, "is 1.3.0")],
)
def test_from_1_0_0_a_break_without_a_major_version_fails(
    project: Project,
    git: GitRunner,
    capsys: pytest.CaptureFixture[str],
    fragment: str,
    next_release: str,
) -> None:
    git(project.root, "tag", "v1.2.0")
    assert project.check("1.2.0", fragment) == 1
    error = capsys.readouterr().err
    assert "breaks against v1.2.0:" in error
    assert f"The next release {next_release}, and a break needs version 2.0.0." in error


def test_a_breaking_entry_does_not_help_when_the_pull_request_sets_a_minor_version(
    project: Project,
    git: GitRunner,
) -> None:
    git(project.root, "tag", "v1.1.0")
    assert project.check("1.1.0", BREAK) == 0
    pyproject = project.root / "pyproject.toml"
    pyproject.write_text(pyproject.read_text(encoding="utf-8").replace("1.1.0", "1.5.0"), encoding="utf-8")
    assert api_breaks.main(["--base", "origin/main"]) == 1


def test_from_1_0_0_the_newest_release_tag_is_the_reference_and_a_major_version_passes(
    project: Project,
    git: GitRunner,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for tag in ("v0.19.6", "v1.9.0", "v1.10.0", "v2.0.0rc1", "vendor"):
        git(project.root, "tag", tag)
    assert project.check("1.10.0", BREAK) == 0
    assert project.loader.references == ["v1.10.0"]
    assert "The next version is 2.0.0." in capsys.readouterr().out


def test_1_0_0_is_the_first_reference_tag(project: Project, git: GitRunner) -> None:
    git(project.root, "tag", "v1.0.0")
    assert api_breaks.newest_stable_release(project.root) == (1, 0, 0)


def test_an_api_without_a_break_passes(
    monkeypatch: pytest.MonkeyPatch,
    project: Project,
    old_package: griffe.Module,
) -> None:
    monkeypatch.setattr(api_breaks.griffe, "load", FakeLoad(old_package))
    assert project.check("0.19.6", FIX) == 0


def test_as_module_rejects_another_kind_of_object() -> None:
    with pytest.raises(TypeError, match="ebaml is not a module, but Class"):
        api_breaks.as_module(griffe.Class("pkg"))
